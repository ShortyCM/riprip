/*!
# Rip Rip Hooray: Lookup and Syndrome.
*/

use crate::{
	cache_path,
	CACHE_SCRATCH,
	ctdb_lookup_path,
	fetch,
	macros::log,
	RipOptions,
	SAMPLES_PER_SECTOR,
};
use cdtoc::{
	CtdbLookup,
	CtdbLookupEntry,
	CtdbParityData,
	CtdbParitySettings,
	Toc,
};
use std::{
	num::NonZeroU16,
	ops::Range,
};



/// # CTDB Lookup Entry.
pub(super) struct Entry {
	/// # Entry ID.
	id: u64,

	/// # Checksum Confidence.
	confidence: NonZeroU16,

	/// # Full Disc Checksum.
	disc_checksum: u32,

	/// # Track Sample Ranges and Checksums.
	checks: Vec<(Range<usize>, u32)>,

	/// # Parity Syndrome (First Channel Lane).
	reference: CtdbParitySettings,

	/// # Parity Data.
	parity_data: CtdbParityData,
}

impl Entry {
	/// # CTDB Lookup.
	///
	/// Fetch and parse the album record from the CUETools database, and tease
	/// out and return the qualifying entries with their parity data, if any.
	pub(super) fn lookup(toc: &Toc, opts: &RipOptions) -> Option<Vec<Self>> {
		let lookup = fetch_lookup(toc)?;
		let min_confidence = u16::from(opts.confidence());
		let leadin = (toc.audio_leadin() as usize) * usize::from(SAMPLES_PER_SECTOR);
		let mut entries: Vec<Self> = lookup.entries()
			.iter()
			.filter_map(|e| {
				if e.has_parity_data() && e.confidence().get() < min_confidence {
					log!(
						@trace
						"Skipping CTDB parity entry {}; confidence {} is less than minimum ({min_confidence}).",
						e.id(),
						e.confidence(),
					);
					return None;
				}
				let data = fetch_parity(e)?;
				let checks = toc.audio_tracks()
					.zip(e.track_checksums().iter().copied())
					.filter_map(|(track, crc)|
						// Zero is treated like "no checksum".
						if crc == 0 {
							std::hint::cold_path();
							None
						}
						else {
							let rng = track.sector_range();
							let start = ((rng.start as usize) * usize::from(SAMPLES_PER_SECTOR)).checked_sub(leadin)?;
							let end = ((rng.end as usize) & usize::from(SAMPLES_PER_SECTOR)).checked_sub(leadin)?;
							Some((start..end, crc))
						}
					)
					.collect();
				Some(Self {
					id: e.id(),
					confidence: e.confidence(),
					disc_checksum: e.disc_checksum(),
					checks,
					reference: e.parity_settings(),
					parity_data: data,
				})
			})
			.collect();

		if entries.is_empty() { return None; }
		entries.sort_by_key(|entry| std::cmp::Reverse(entry.confidence));
		Some(entries)
	}
}

impl Entry {
	#[must_use]
	/// # Entry ID.
	pub(super) const fn id(&self) -> u64 { self.id }

	#[must_use]
	/// # Confidence.
	pub(super) const fn confidence(&self) -> NonZeroU16 { self.confidence }

	#[must_use]
	/// # Disc Checksum.
	pub(super) const fn disc_checksum(&self) -> u32 { self.disc_checksum }

	#[must_use]
	/// # Track Sample Ranges and Checksums.
	pub(super) const fn checks(&self) -> &[(Range<usize>, u32)] {
		self.checks.as_slice()
	}

	#[must_use]
	/// # Parity URL.
	pub(super) const fn parity_data(&self) -> &[u16] { self.parity_data.as_slice() }

	#[must_use]
	/// # Reference Syndrome.
	pub(super) const fn reference(&self) -> &CtdbParitySettings { &self.reference }
}



/// # Fetch/Parse Lookup.
fn fetch_lookup(toc: &Toc) -> Option<CtdbLookup> {
	let dst = ctdb_lookup_path(toc).ok()?;
	let raw = fetch(&dst, Some(toc.ctdb_lookup_url()))?;

	let Ok(xml) = std::str::from_utf8(&raw) else {
		std::hint::cold_path();
		log!(@trace [raw] "Raw CTDB lookup contains invalid UTF-8.");
		return None;
	};
	CtdbLookup::from_xml(xml, toc).ok()
}

/// # Fetch/Parse Parity Data.
fn fetch_parity(entry: &CtdbLookupEntry) -> Option<CtdbParityData> {
	let url = entry.parity_data_url()?;
	let dst = cache_path(format!("{CACHE_SCRATCH}/ctdb-parity__{}.bin", entry.id())).ok()?;
	let raw = fetch(&dst, Some(&url))?;

	let Some(data) = entry.parity_settings().parse_parity_data(&raw) else {
		std::hint::cold_path();
		log!(@trace [url, raw] "Unable to parse CTDB parity data.");
		return None;
	};
	Some(data)
}



#[cfg(test)]
mod tests {
	use crate::{
		KillSwitch,
		SAMPLES_PER_SECTOR,
	};
	use std::{
		num::NonZeroU16,
		sync::{
			Arc,
			atomic::AtomicBool,
			LazyLock,
		},
	};
	use super::*;
	use super::super::{
		lookup::Entry,
		pcm_frame,
		repair::{
			Geometry,
			Quality,
			Rejection,
			Snapshot,
			unchanged_crcs,
		},
		rs::MAX_PARITY,
		SymbolCount,
	};

	/// # Pseudo Killswitch Bool.
	static ACTIVE: LazyLock<Arc<AtomicBool>> = LazyLock::new(|| Arc::new(AtomicBool::new(false)));

	/// # Samples Per Sector.
	const SECTOR: usize = SAMPLES_PER_SECTOR as usize;

	/// # Samples to Bytes.
	fn bytes(pcm: &[u16]) -> Vec<u8> {
		pcm.as_chunks::<2>().0.iter().flat_map(|&frame| pcm_frame(frame)).collect()
	}

	/// # CRC32 Wrapper.
	fn crc(pcm: &[u16], range: std::ops::Range<usize>) -> u32 {
		crc32fast::hash(&bytes(&pcm[2 * range.start..2 * range.end]))
	}

	/// # Field Product.
	///
	/// Multiply in the polynomial basis, independently of the decoder's tables.
	fn field_product(a: u16, b: u16) -> u16 {
		let mut bits = u32::from(a);
		let mut product = 0;
		for i in 0..16 {
			if b & (1 << i) != 0 { product ^= bits; }
			bits <<= 1;
			if bits & 0x1_0000 != 0 { bits ^= 0x1_100b; }
		}
		u16::try_from(product).expect("reduced field element")
	}

	/// # Fixture.
	fn fixture(frames: usize) -> Vec<u16> {
		let mut rng = 0x6158_47f0_u32;
		(0..frames * 2).map(|_| {
			rng ^= rng << 13;
			rng ^= rng >> 17;
			rng ^= rng << 5;
			u16::from_le_bytes([rng.to_le_bytes()[0], rng.to_le_bytes()[1]])
		}).collect()
	}

	/// # Get Kill Switch.
	fn kill_switch() -> KillSwitch { KillSwitch::from(&*ACTIVE) }

	/// # Reference Syndrome.
	///
	/// Build wire-order syndromes by summing columns of the parity check matrix.
	fn reference<const S: u16>(
		pcm: &[u16],
		geometry: Geometry<S>,
		offset: isize,
		roots: usize,
	) -> Vec<u16> {
		let first = 2 * geometry.window(offset).start;
		let mut out = vec![0; (Geometry::<S>::LANES.get() as usize) * roots];
		let mut root = 1;
		for row in out.chunks_exact_mut(usize::from(Geometry::<S>::LANES.get())) {
			let mut weight = 1;
			for at in (0..usize::from(geometry.rows().get())).rev() {
				let start = first + at * usize::from(Geometry::<S>::LANES.get());
				for (s, &word) in row.iter_mut().zip(&pcm[start..start + usize::from(Geometry::<S>::LANES.get())]) {
					*s ^= field_product(word, weight);
				}
				root_assert(weight);
				weight = field_product(weight, root);
			}
			root = field_product(root, 2);
		}
		out
	}

	/// # Make Entry.
	fn record<const S: u16>(
		pcm: &[u16],
		geometry: Geometry<S>,
		offset: isize,
		split: usize,
	) -> Entry {
		let window = geometry.window(offset);
		let pivot = split.checked_add_signed(offset).expect("test boundary in range");
		Entry {
			id: 1,
			confidence: NonZeroU16::new(12).unwrap(),
			disc_checksum: crc(pcm, window.clone()),
			checks: vec![
				(0..split, crc(pcm, window.start..pivot)),
				(split..pcm.len() / 2, crc(pcm, pivot..window.end)),
			],
			reference: CtdbParitySettings::Npar8([0_u16; 8]),
			parity_data: CtdbParityData::Npar8(Box::from([0_u16; 94_080])),
		}
	}

	/// # NonZero Root.
	fn root_assert(root: u16) { assert_ne!(root, 0, "syndrome weight must be invertible"); }

	#[test]
	/// A whole-sector burst straddles a track boundary and one interleave wrap.
	fn interleaved_sectors_and_pressing_offsets() {
		const STRIDE: usize = 3 * SECTOR;

		let frames = 43 * SECTOR;
		let geometry = Geometry::<{STRIDE as u16}>::new(frames).expect("test geometry");
		let original = fixture(frames);
		for offset in [0, -173, 191] {
			let split = frames / 2;
			let entry = record(&original, geometry, offset, split);
			let parity = reference(&original, geometry, offset, 8);
			let mut damaged = original.clone();
			let mut flags = vec![Quality::Likely; frames];
			let wrap = geometry.window(offset).start + 6 * STRIDE;
			for frame in wrap - SECTOR / 2..wrap + SECTOR / 2 {
				damaged[2 * frame] ^= 0x430b;
				damaged[2 * frame + 1] ^= 0x9593;
				flags[frame] = Quality::Erasure;
			}
			for frame in split - 93..split + 61 {
				damaged[2 * frame + 1] ^= 0xffff;
				flags[frame] = Quality::Weak;
			}
			damaged[2 * (split + 127)] ^= 0x080d;
			let snapshot = Snapshot::new(
				geometry,
				&damaged,
				&flags,
				SymbolCount::Eight,
				kill_switch(),
			)
				.expect("test snapshot");
			let repair = snapshot.find(&entry, &parity, kill_switch())
				.expect("verified reconstruction");
			assert_eq!(repair.offset, offset, "pressing offset");
			for (word, delta) in repair.corrections { damaged[word] ^= delta; }
			assert!(bytes(&damaged) == bytes(&original), "PCM is byte-for-byte identical");
		}
	}

	#[test]
	fn errors_erasures_and_mixed_capacity_boundaries() {
		const STRIDE: usize = 9;

		let geometry = Geometry::<{STRIDE as u16}>::new(83 * 9 + 4).expect("test geometry");
		let frames = 83 * 9 + 4;
		let original = fixture(frames);
		let entry = record(&original, geometry, 0, 344);
		let parity = reference(&original, geometry, 0, MAX_PARITY);
		let start = geometry.window(0).start;

		for (errors, erasures, should_repair) in [
			(1, 0, true), (8, 0, true), (0, 16, true), (4, 8, true),
			(7, 2, true), (2, 12, true), (9, 0, false), (0, 17, false), (5, 7, false),
		] {
			let mut damaged = original.clone();
			let mut flags = vec![Quality::Likely; frames];
			for i in 0..(errors + erasures) {
				let frame = start + (i * 3 + 1) * STRIDE + 2;
				damaged[frame * 2] ^= 0xb351;
				if i < erasures { flags[frame] = Quality::Erasure; }
			}
			let snapshot = Snapshot::new(
				geometry,
				&damaged,
				&flags,
				SymbolCount::Sixteen,
				kill_switch(),
			).expect("test snapshot");
			let repair = snapshot.find(&entry, &parity, kill_switch());
			assert_eq!(
				repair.is_ok(),
				should_repair,
				"{errors} errors and {erasures} erasures",
			);
			if let Ok(repair) = repair {
				for (word, delta) in repair.corrections { damaged[word] ^= delta; }
				assert!(
					bytes(&damaged) == bytes(&original),
					"PCM is byte-for-byte identical",
				);
			}
		}
	}

	#[test]
	fn checksum_and_protected_samples_gate_acceptance() {
		let frames = 503;
		let geometry = Geometry::<26>::new(frames).expect("test geometry");
		let original = fixture(frames);
		let parity = reference(&original, geometry, 0, 8);
		let mut damaged = original.clone();
		damaged[105] ^= 1;
		damaged[1] ^= 0x2a; // Outside the protected part of the audio image.
		let mut flags = vec![Quality::Likely; frames];
		flags[0] = Quality::Erasure;
		flags[52] = Quality::Trusted;
		let mut entry = record(&original, geometry, 0, 251);
		let snapshot = Snapshot::new(geometry, &damaged, &flags, SymbolCount::Eight, kill_switch())
			.expect("test snapshot");
		assert!(
			snapshot.find(&entry, &parity, kill_switch()).is_err(),
			"preserve verified PCM",
		);
		flags[52] = Quality::Erasure;
		let snapshot = Snapshot::new(geometry, &damaged, &flags, SymbolCount::Eight, kill_switch())
			.expect("test snapshot");
		entry.disc_checksum ^= 1;
		assert_eq!(
			snapshot.find(&entry, &parity, kill_switch()).err(),
			Some(Rejection::Checksum),
			"reject a wrong disc CRC",
		);
		entry.disc_checksum ^= 1;
		entry.checks[0].1 ^= 1;
		assert_eq!(
			snapshot.find(&entry, &parity, kill_switch()).err(),
			Some(Rejection::Checksum),
			"reject a wrong track CRC",
		);
		entry.checks[0].1 ^= 1;
		let repair = snapshot.find(&entry, &parity, kill_switch()).expect("correct CRCs");
		assert_eq!(repair.corrections, [(105, 1)], "do not change unprotected PCM");
	}

	#[test]
	fn false_erasure_hints_do_not_block_a_verified_error_only_repair() {
		const STRIDE: usize = 31;

		let frames = 609;
		let geometry = Geometry::<{STRIDE as u16}>::new(frames).unwrap();
		let original = fixture(frames);
		let entry = record(&original, geometry, 0, 300);
		let parity = reference(&original, geometry, 0, 4);
		let mut damaged = original.clone();
		let mut flags = vec![Quality::Likely; frames];

		// A multiple of the generator has zero syndrome. Splitting its five
		// consecutive nonzero coefficients between genuine errors and another
		// plausible patch makes two syndrome-valid decodes.
		let mut generator = [1, 0, 0, 0, 0];
		let mut root = 1;
		for degree in 1..=4 {
			for i in (1..=degree).rev() {
				generator[i] ^= field_product(generator[i - 1], root);
			}
			root = field_product(root, 2);
		}
		let lane_frame = |row: usize| geometry.window(0).start + (3 + row) * STRIDE + 9;
		damaged[lane_frame(0) * 2] ^= generator[0];
		damaged[lane_frame(1) * 2] ^= generator[1];
		flags[lane_frame(2)] = Quality::Erasure;
		flags[lane_frame(3)] = Quality::Erasure;
		let snapshot = Snapshot::new(geometry, &damaged, &flags, SymbolCount::Four, kill_switch()).unwrap();
		let repair = snapshot.find(&entry, &parity, kill_switch())
			.expect("CRC selects the actual repair");
		for (at, delta) in repair.corrections { damaged[at] ^= delta; }
		assert_eq!(
			bytes(&damaged),
			bytes(&original),
			"the right byte values survive misleading C2",
		);
	}

	#[test]
	fn shifted_crc_scan_matches_independent_pcm_slices() {
		let frames = 780;
		let geometry = Geometry::<39>::new(frames).expect("test geometry");
		let pcm = fixture(frames);
		for (offset, checksum) in unchanged_crcs(&pcm, geometry, kill_switch()) {
			assert_eq!(checksum, crc(&pcm, geometry.window(offset)), "offset {offset}");
		}
	}

	#[test]
	fn verified_checkpoint_keeps_only_reachable_guards_and_htoa_pending() {
		use super::super::{Audio, track_coverage};
		use crate::{RipOptions, ReadOffset, rip::RipEntry};
		let toc = cdtoc::Toc::from_cdtoc("2+326+35F+396").unwrap();
		let opts = RipOptions::default().with_offset(ReadOffset::try_from(6).unwrap());
		assert!(toc.htoa().is_some(), "the fixture has audio before track one");
		let first = toc.audio_leadin_normalized().cast_signed() * 588;
		let length = usize::try_from(toc.duration().samples()).unwrap();
		let split = usize::try_from(toc.audio_tracks().next().unwrap().duration().samples()).unwrap();
		let mut audio = Audio {
			pcm: Vec::new(), quality: vec![Quality::Likely; length],
			boundaries: vec![0, split, length], missing: 0, overlap_changes: Vec::new(),
		};
		audio.quality[0] = Quality::Weak;
		audio.quality[split / 2] = Quality::Erasure;
		audio.quality[length - 1] = Quality::Erasure;
		let window = 10..length - 10;
		let mut coverage = track_coverage(&toc, &opts, &audio, window.clone());
		let mut first_track = RipEntry::new(&toc, 1, 0).unwrap();
		first_track.dst = Some("01.wav".into());
		first_track.ctdb_coverage = coverage.remove(&1);
		let guard = first_track.ctdb_coverage.as_ref().unwrap();
		assert!(guard.needs_sample(first), "keep the reachable leading guard");
		assert!(! guard.needs_sample(first + 10), "skip the verified audio at the boundary");
		assert!(! first_track.skippable(), "an uncertain reachable guard still needs a pass");

		let mut last_track = RipEntry::new(&toc, 2, 0).unwrap();
		last_track.dst = Some("02.wav".into());
		last_track.ctdb_coverage = coverage.remove(&2);
		assert!(
			last_track.skippable(),
			"an offset-inaccessible tail cannot benefit from more passes",
		);
		let htoa = RipEntry::new(&toc, 0, 0).unwrap();
		assert!(coverage.is_empty() && !htoa.skippable(), "CTDB adds no coverage for HTOA");

		audio.quality[0] = Quality::Likely;
		first_track.ctdb_coverage = track_coverage(&toc, &opts, &audio, window).remove(&1);
		assert!(first_track.skippable(), "another pass recovered the final reachable guard");
	}

	#[test]
	fn rejects_crc_valid_patches_at_ambiguous_offsets() {
		let geometry = Geometry::<10>::new(260).unwrap();
		let mut original = vec![0; 520];
		original[211] = 0x7e55;
		let damaged = vec![0; 520];
		let quality = vec![Quality::Likely; 260];
		let entry = record(&original, geometry, 0, 130);
		let parity = reference(&original, geometry, 0, 4);
		let snapshot = Snapshot::new(geometry, &damaged, &quality, SymbolCount::Four, kill_switch())
			.expect("test snapshot");
		assert_eq!(
			snapshot.find(&entry, &parity, kill_switch()).err(),
			Some(Rejection::Ambiguous),
			"the same pulse can be synthesized at different positions relative to the local rip",
		);
	}
}

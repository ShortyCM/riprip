/*!
# Rip Rip Hooray: Repair (Interleaving, Offsets, and CRC)
*/

use super::{
	lookup::Entry,
	rs::{
		Field,
		MAX_PARITY,
	},
	SymbolCount,
};
use crate::KillSwitch;
use crc32fast::Hasher;
use std::{
	num::NonZeroU16,
	ops::Range,
};



#[derive(Debug, Clone, Copy)]
/// # Repair Geometry.
///
/// This struct holds the interval that CTDB covers and its shortened RS
/// dimensions.
pub(super) struct Geometry<const S: u16 = { super::STRIDE.get() }> {
	/// # Number of Complete Protected Rows.
	rows: NonZeroU16,
}

impl<const S: u16> Geometry<S> {
	/// # Stride.
	///
	/// The number of stereo samples per row.
	pub(super) const STRIDE: NonZeroU16 = NonZeroU16::new(S).unwrap();

	/// # Lanes.
	///
	/// There are two 16-bit lanes per stereo frame in a row.
	pub(super) const LANES: NonZeroU16 = NonZeroU16::new(2 * S).unwrap();

	#[expect(clippy::cast_possible_wrap, reason = "False positive.")]
	/// # Max Alignment Offset.
	const MAX_ALIGN: isize = (S as isize) - 1;

	#[expect(clippy::cast_possible_truncation, reason = "False positive.")]
	/// # New.
	///
	/// Determine the number of full protected rows in the audio image, given
	/// the stride and total frame count.
	pub(super) const fn new(frames: usize) -> Option<Self> {
		const {
			assert!(S != 0 && S <= 5880, "BUG: geometry stride must be 1..=5880.");
		}

		if
			let Some(rows) = (frames / (S as usize)).checked_sub(2) &&
			rows + MAX_PARITY <= (u16::MAX as usize) &&
			let Some(rows) = NonZeroU16::new(rows as u16)
		{
			Some(Self { rows })
		}
		else { None }
	}

	/// # Rows.
	pub(super) const fn rows(self) -> NonZeroU16 { self.rows }

	/// # Protected Range.
	///
	/// Return the sector range after an offset is applied.
	pub(super) const fn window(self, offset: isize) -> Range<usize> {
		let start = (S as usize).saturating_add_signed(offset);
		start..start + (self.rows().get() as usize) * (S as usize)
	}
}



#[derive(Debug, Clone, Copy, Eq, PartialEq)]
/// # Sample Quality.
///
/// Classifies the quality of a stereo frame in a recovery snapshot.
pub(super) enum Quality {
	/// # Trusted.
	///
	/// Independently verified by the existing per-track verifier.
	Trusted,

	/// # Likely.
	///
	/// Repeated physical reads agreed.
	Likely,

	/// # Weak.
	///
	/// A physical candidate exists, but lacks a qualifying majority.
	Weak,

	/// # Erasure.
	///
	/// The drive reported C2, or a frame could not be read.
	Erasure,
}



#[derive(Debug, Clone, Copy, Eq, PartialEq)]
/// # Repair State Errors.
///
/// This enum is used to qualify the furthest validation reached without
/// obtaining a unique repair.
pub(super) enum Rejection {
	/// No alignment passed the sampled codeword checks.
	Alignment,

	/// The candidate could not correct every lane while preserving trusted words.
	Codeword,

	/// A complete decoding disagreed with the published checksums.
	Checksum,

	/// Two alignments yielded distinct checksum-verified changes.
	Ambiguous,

	/// The caller cancelled the work.
	Cancelled,
}



#[derive(Debug, Clone, Eq, PartialEq)]
/// # Repair Details.
///
/// This struct holds a CRC-verified set of XOR corrections in original,
/// drive-corrected coordinates.
pub(super) struct Repair {
	/// # Pressing Alignment (Stereo Frames).
	offset: isize,

	/// # Word Positions in the Local Audio Image and Their XOR Changes.
	corrections: Vec<(usize, u16)>,
}

impl Repair {
	#[must_use]
	/// # From Offset.
	pub(super) const fn new(offset: isize) -> Self {
		Self { offset, corrections: Vec::new() }
	}

	#[must_use]
	/// # Offset.
	pub(super) const fn offset(&self) -> isize { self.offset }

	#[must_use]
	/// # Corrections.
	pub(super) const fn corrections(&self) -> &[(usize, u16)] {
		self.corrections.as_slice()
	}
}



#[derive(Debug)]
/// # Repair State Snapshot.
///
/// The reusable, unshifted syndromes and quality distribution of one snapshot.
///
/// TODO: drop H once Rust allows generics in "expressions".
pub(super) struct Snapshot<'a, const S: u16 = { super::STRIDE.get() }, const H: usize = { super::STRIDE.get() as usize }> {
	/// # Image Dimensions and Protected Window.
	geometry: Geometry<S>,

	/// # Original PCM.
	///
	/// This is referenced for the checksums and offset scan.
	pcm: &'a [u16],

	/// # Frame Quality.
	///
	/// Evidence per stereo frame, including the excluded edges.
	quality: &'a [Quality],

	/// # Unshifted Syndromes, in Wire Order.
	syndromes: Vec<u16>,

	/// # Unshifted Quality Hints.
	///
	/// This holds one entry per stereo frame in a row.
	hints: Box<[LaneHints; H]>,
}

impl<'a, const S: u16, const H: usize> Snapshot<'a, S, H> {
	/// # Stride.
	const STRIDE: NonZeroU16 = Geometry::<S>::STRIDE;

	/// # Lanes.
	const LANES: NonZeroU16 = Geometry::<S>::LANES;

	/// # Max Alignment Offset.
	const MAX_ALIGN: isize = Geometry::<S>::MAX_ALIGN;

	/// # New Instance.
	///
	/// Evaluate each unshifted lane once, independent of the lookup entries.
	pub(super) fn new(
		geometry: Geometry<S>,
		pcm: &'a [u16],
		quality: &'a [Quality],
		roots: SymbolCount,
		killed: KillSwitch,
	) -> Option<Self> {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		let range = geometry.window(0);
		let samples = &pcm.get(2 * range.start..2 * range.end)?;

		// Sort out the symbols.
		let mut syndromes = vec![0_u16; (Self::LANES.get() as usize) * (roots as usize)];
		for (root, sums) in syndromes.chunks_exact_mut(usize::from(Self::LANES.get())).enumerate() {
			if killed.killed() { return None; }

			let [low, high] = Field::multiplier(Field::alpha(root));

			for row in samples.chunks_exact(usize::from(Self::LANES.get())) {
				for (sum, &symbol) in sums.iter_mut().zip(row) {
					let [lo, hi] = sum.to_le_bytes();
					*sum = low[usize::from(lo)] ^ high[usize::from(hi)] ^ symbol;
				}
			}
		}

		// Sort out the hints.
		let mut hints = vec![LaneHints::default(); H];
		for (row, quality) in quality[range].chunks_exact(usize::from(Self::STRIDE.get())).enumerate() {
			for (hint, &quality) in hints.iter_mut().zip(quality) {
				hint.remember(row, quality);
			}
		}
		let hints: Box<[LaneHints; H]> = hints.try_into().ok()?;

		Some(Self { geometry, pcm, quality, syndromes, hints })
	}

	/// # Find Alignment.
	///
	/// Find an alignment whose corrections satisfy the published checksums.
	pub(super) fn find(&self, entry: &Entry, reference: &[u16], killed: KillSwitch)
	-> Result<Repair, Rejection> {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		let offsets = std::iter::once(0).chain((1..=Self::MAX_ALIGN).flat_map(|n| [n, -n]));

		let mut verified: Option<Repair> = None;
		let mut reason = Rejection::Alignment;
		for offset in offsets {
			if killed.killed() { return Err(Rejection::Cancelled); }

			let roots = reference.len() / usize::from(Self::LANES.get());

			// Any valid alignment has decodable syndromes in these lanes.
			// They span the stride so a shifted or silent first lane does
			// not cause a full decode for every offset.
			let anchors = [0, 1, usize::from(Self::LANES.get()) / 4, usize::from(Self::LANES.get()) / 2, 3 * usize::from(Self::LANES.get()) / 4, usize::from(Self::LANES.get()) - 1];
			if ! anchors.into_iter().all(|lane| {
				self.with_hints(lane / 2, offset, |hint| {
					self.decode_lane(lane, offset, reference, roots, hint, Hints::Known).is_some()
				})
			}) { continue; }

			if reason == Rejection::Alignment { reason = Rejection::Codeword; }
			let window = self.geometry.window(offset);
			for hints in [Hints::Known, Hints::Unknown, Hints::Suspect] {
				let Some(corrections) = self.solve(offset, reference, hints, killed) else { break; };

				// Identical patches give exactly the same local PCM, even
				// when more than one pressing alignment can explain it.
				if verified.as_ref().is_some_and(|repair| repair.corrections == corrections) { break; }

				// Failure after this will be checksum-related.
				reason = Rejection::Checksum;
				if
					checksum(self.pcm, window.clone(), &corrections) == entry.disc_checksum() &&
					matches_tracks(self.pcm, entry, window.clone(), offset, &corrections)
				{
					// No corrections?
					if corrections.is_empty() { return Ok(Repair::new(offset)); }

					// Two verifications?!
					if verified.is_some() { return Err(Rejection::Ambiguous); }

					// Store the result and back around again.
					verified = Some(Repair { offset, corrections });
					break;
				}
			}
		}

		if killed.killed() { Err(Rejection::Cancelled) }
		else { verified.ok_or(reason) }
	}

	/// # Make Candidate!
	///
	/// Assemble a complete candidate at one alignment.
	fn solve(&self, offset: isize, reference: &[u16], hints: Hints, killed: KillSwitch)
	-> Option<Vec<(usize, u16)>> {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		let start = self.geometry.window(offset).start * 2;
		let roots = reference.len() / usize::from(Self::LANES.get());
		let mut corrections = Vec::new();
		for frame in 0..usize::from(Self::STRIDE.get()) {
			if killed.killed() { return None; }

			self.with_hints(frame, offset, |hint| {
				for lane in [frame * 2, frame * 2 + 1] {
					let changes = self.decode_lane(lane, offset, reference, roots, hint, hints)?;
					corrections.extend(changes.into_iter().map(|(row, magnitude)| {
						(start + lane + row * usize::from(Self::LANES.get()), magnitude)
					}));
				}
				Some(())
			})?;
		}
		corrections.sort_unstable_by_key(|&(word, _)| word);
		Some(corrections)
	}

	/// # Re-Index w/ Hints.
	///
	/// Re-index a lane at a pressing offset using the unshifted recovery
	/// statistics.
	fn with_hints<T>(
		&self,
		frame: usize,
		offset: isize,
		f: impl FnOnce(&LaneHints) -> T,
	) -> T {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		let shifted = usize::from(Self::STRIDE.get())
			.saturating_add_signed(offset) // Offset is ± Self::MAX_ALIGN.
			+ frame;
		let lane = shifted % usize::from(Self::STRIDE.get());
		let hint = &self.hints[lane];
		let rollover = (shifted / usize::from(Self::STRIDE.get())).cast_signed() - 1;
		if rollover == 0 { return f(hint); }
		let end = usize::from(self.geometry.rows().get()) * usize::from(Self::STRIDE.get()) + lane;
		f(&hint.shifted(
			self.geometry,
			rollover,
			self.quality[lane],
			self.quality[usize::from(Self::STRIDE.get()) + lane],
			self.quality[end],
			self.quality[end + usize::from(Self::STRIDE.get())]
		))
	}

	/// # Decode Lane.
	///
	/// Recover one lane without modifying the underlying samples.
	fn decode_lane(
		&self,
		lane: usize,
		offset: isize,
		reference: &[u16],
		roots: usize,
		hint: &LaneHints,
		order: Hints,
	) -> Option<Vec<(usize, u16)>> {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		// This should never fail, but it's good to remind the compiler.
		if
			MAX_PARITY < roots ||
			reference.len() <= roots.saturating_sub(1) * usize::from(Self::LANES.get()) + lane
		{
			std::hint::cold_path();
			return None;
		}

		let window = self.geometry.window(offset);
		let start = window.start * 2 + lane;
		let first_frame = start / 2;
		let mut delta = [0; MAX_PARITY];
		for (root, diff) in delta[..roots].iter_mut().enumerate() {
			*diff = self.shifted_syndrome(root, start) ^ reference[root * usize::from(Self::LANES.get()) + lane];
		}

		let erased = hint.erased.get(..hint.erasures);
		let suspect =
			if hint.suspects == hint.erasures { None }
			else { hint.suspect.get(..hint.suspects) };
		let unknown = Some(&[][..]);
		let orders = match order {
			Hints::Known =>   [erased.filter(|_| hint.erasures != 0), unknown, suspect],
			Hints::Unknown => [unknown, erased.filter(|_| hint.erasures != 0), suspect],
			Hints::Suspect => [suspect, erased.filter(|_| hint.erasures != 0), unknown],
		};
		orders.into_iter().flatten().find_map(|rows| {
			Field::decode(&delta[..roots], self.geometry.rows(), rows)
				.filter(|patch| patch.iter().all(|&(row, _)| {
					self.quality[first_frame + row * usize::from(Self::STRIDE.get())] != Quality::Trusted
				}))
		})
	}

	#[inline]
	/// # Shfit Syndrome.
	///
	/// Evaluate the shifted lane by dropping and adding its edge terms.
	fn shifted_syndrome(&self, root: usize, start: usize) -> u16 {
		const {
			assert!(
				S as usize == H &&
				Self::STRIDE.get() as usize == H,
				"BUG: STRIDE sizes must match.",
			);
		}

		let lane = start % usize::from(Self::LANES.get());
		let base = self.syndromes[root * usize::from(Self::LANES.get()) + lane];
		let last = usize::from(self.geometry.rows().get()) * usize::from(Self::LANES.get()) + lane;
		let leading_power = root * (usize::from(self.geometry.rows().get()) - 1);
		if start < usize::from(Self::LANES.get()) {
			Field::mul_alpha(base ^ self.pcm[last], 65_535 - root) ^
			Field::mul_alpha(self.pcm[lane], leading_power)
		}
		else if start >= 2 * usize::from(Self::LANES.get()) {
			Field::mul_alpha(
				base ^ Field::mul_alpha(self.pcm[usize::from(Self::LANES.get()) + lane], leading_power),
				root,
			) ^
			self.pcm[last + usize::from(Self::LANES.get())]
		}
		else { base }
	}
}



#[derive(Debug, Clone, Copy)]
/// # Ordering Hints.
///
/// Ordering for credible location hints when a lane has several decodes.
enum Hints {
	/// # Prefer C2 and Unread Positions.
	Known,

	/// # Prefer Correcting w/o Erasures.
	///
	/// Used in case C2 overreported.
	Unknown,

	/// # Prefer Treating All Low-Quality Positions as Located Erasures.
	Suspect,
}



#[derive(Debug, Default, Clone, Copy)]
/// # Lane Hints.
///
/// A codeword's known erasures and all uncertain positions, capped for
/// decoding.
struct LaneHints {
	/// # Leading Known-Erasure Rows (Up to the Decoding Budget).
	erased: [usize; MAX_PARITY + 2],

	/// # Leading Suspect Rows, Including Possible Erasures.
	suspect: [usize; MAX_PARITY + 2],

	/// # Total Known-Erasure Count, Including Suspects.
	erasures: usize,

	/// # Total Suspect Count, Including Erasures.
	suspects: usize,
}

impl LaneHints {
	/// # Add Evidence.
	///
	/// Add evidence from one row without growing the decoding arrays.
	const fn remember(&mut self, row: usize, quality: Quality) {
		const LEN: usize = MAX_PARITY + 2;

		if matches!(quality, Quality::Weak | Quality::Erasure) {
			if matches!(quality, Quality::Erasure) {
				if self.erasures < LEN { self.erased[self.erasures] = row; }
				self.erasures += 1;
			}

			if self.suspects < LEN { self.suspect[self.suspects] = row; }
			self.suspects += 1;
		}
	}

	/// # Shift Row.
	///
	/// Return a copy of the lane hints with the edge row into or out of a
	/// shifted lane replaced.
	const fn shifted<const S: u16>(
		&self,
		geometry: Geometry<S>,
		rollover: isize,
		before: Quality,
		first: Quality,
		last: Quality,
		after: Quality,
	) -> Self {
		const LEN: usize = MAX_PARITY + 2;

		/// # Map Hints.
		///
		/// A sub-stride offset preserves each lane's order and can replace
		/// at most its first or last element.
		///
		/// This method returns a new set and count, shifted accordingly.
		const fn map<const S: u16>(
			geometry: Geometry<S>,
			rollover: isize,
			rows: &[usize; LEN],
			count: usize,
			drop: bool,
			add: bool,
		) -> ([usize; LEN], usize) {
			let mut out = [0_usize; LEN];

			let mut len = (add && rollover < 0) as usize;
			let mut i = 0;
			while i < LEN && i < count {
				if
					let Some(row) = rows[i].checked_add_signed(-rollover) &&
					row < (geometry.rows().get() as usize) &&
					len < LEN
				{
					out[len] = row;
					len += 1;
				}
				i += 1;
			}

			if add && rollover > 0 && len < LEN {
				out[len] = (geometry.rows().get() as usize) - 1;
			}

			(out, count - (drop as usize) + (add as usize))
		}

		let (drop, add) = if rollover > 0 { (first, after) } else { (last, before) };
		let (erased, erasures) = map(
			geometry,
			rollover,
			&self.erased,
			self.erasures,
			matches!(drop, Quality::Erasure),
			matches!(add, Quality::Erasure),
		);
		let (suspect, suspects) = map(
			geometry,
			rollover,
			&self.suspect,
			self.suspects,
			matches!(drop, Quality::Weak | Quality::Erasure),
			matches!(add, Quality::Weak | Quality::Erasure),
		);
		Self { erased, suspect, erasures, suspects }
	}
}



/// # CRC with Corrections.
///
/// Stream a checksummed interval with the proposed corrections applied,
/// returning the resulting CRC32 checksum.
pub(super) fn checksum(pcm: &[u16], range: Range<usize>, corrections: &[(usize, u16)])
-> u32 {
	let first = range.start * 2;
	let end = range.end * 2;
	let Some(slice) = pcm.get(first..end) else {
		// This shouldn't ever fail.
		std::hint::cold_path();
		return 0;
	};

	let mut crc = Hasher::new();
	let mut buffer = [0_u8; 8192];
	let mut changes = corrections[corrections.partition_point(|&(word, _)| word < first)..]
		.iter()
		.peekable();
	for (block, symbols) in slice.chunks(buffer.len() / 2).enumerate() {
		let start = first + block * (buffer.len() / 2);
		for (i, (&symbol, bytes)) in symbols.iter().zip(buffer.as_chunks_mut::<2>().0).enumerate() {
			let mut symbol = symbol;
			if let Some(next) = changes.next_if(|&&(word, _)| word == start + i) {
				symbol ^= next.1;
			}
			*bytes = symbol.to_le_bytes();
		}
		crc.update(&buffer[..symbols.len() * 2]);
	}
	crc.finalize()
}

/// # CRC by Offset.
///
/// Calculate the clean-audio CRC for each alignment without rescanning the
/// disc.
pub(super) fn unchanged_crcs<const S: u16>(
	pcm: &[u16],
	geometry: Geometry<S>,
	killed: KillSwitch,
) -> Vec<(isize, u32)> {
	let early = geometry.window(-Geometry::<S>::MAX_ALIGN);
	let late = geometry.window(Geometry::<S>::MAX_ALIGN);
	let offsets = std::iter::once(0).chain((1..=Geometry::<S>::MAX_ALIGN).flat_map(|n| [n, -n]));
	if late.start >= early.end {
		return offsets.take_while(|_| ! killed.killed()).map(|offset| {
			(offset, checksum(pcm, geometry.window(offset), &[]))
		}).collect();
	}

	// The PCM slice should always contain all the ranges, but the compiler
	// might not be able to keep track of that on its own.
	if
		pcm.len() < 2 * late.start ||
		pcm.len() < 2 * late.end ||
		pcm.len() < 2 * early.end
	{
		std::hint::cold_path();
		return Vec::new();
	}

	// Convert head and tail words to bytes for later checking.
	let head: Vec<u8> = pcm[2 * early.start..2 * late.start].iter()
		.flat_map(|word| word.to_le_bytes())
		.collect();

	let tail: Vec<u8> = pcm[2 * early.end..2 * late.end].iter()
		.flat_map(|word| word.to_le_bytes())
		.collect();

	// Pre-check the middle; this won't change.
	let mut middle = Hasher::new();
	for block in pcm[2 * late.start..2 * early.end].chunks(4096) {
		let mut packed = [0; 8192];
		for (&word, out) in block.iter().zip(packed.as_chunks_mut::<2>().0) {
			*out = word.to_le_bytes();
		}
		middle.update(&packed[..block.len() * 2]);
		if killed.killed() { return Vec::new(); }
	}

	// Calculate and return the offsets and checksums at each position.
	offsets.take_while(|_| ! killed.killed()).map(|offset| {
		let edge = (offset + Geometry::<S>::MAX_ALIGN).cast_unsigned() * 4;
		let mut hasher = Hasher::new();
		hasher.update(&head[edge..]);
		hasher.combine(&middle);
		hasher.update(&tail[..edge]);
		(offset, hasher.finalize())
	}).collect()
}

/// # Matches Tracks?
///
/// Check every published track CRC in the pressing's track coordinates.
pub(super) fn matches_tracks(
	pcm: &[u16],
	entry: &Entry,
	window: Range<usize>,
	offset: isize,
	corrections: &[(usize, u16)],
) -> bool {
	entry.checks().iter().all(|(track, expected)| {
		let start =
			if track.start == 0 { window.start }
			else if let Some(start) = track.start.checked_add_signed(offset) { start }
			else { return false; };

		let end =
			if track.end == pcm.len() / 2 { window.end }
			else if let Some(end) = track.end.checked_add_signed(offset) { end }
			else { return false; };

		start < end &&
		end <= pcm.len() / 2 &&
		checksum(pcm, start..end, corrections) == *expected
	})
}

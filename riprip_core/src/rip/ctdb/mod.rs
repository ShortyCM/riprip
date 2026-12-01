/*!
# Rip Rip Hooray: Repair!
*/

mod lookup;
pub(super) mod output;
mod repair;
mod rs;



use crate::{
	cache_path,
	CACHE_SCRATCH,
	KillSwitch,
	macros::log,
	RipOptions,
	RipSample,
	RipState,
	SAMPLES_PER_SECTOR,
	state_path,
};
use cdtoc::{
	Toc,
	Track,
	TrackNumSet,
};
use dactyl::traits::NiceInflection;
use lookup::Entry;
use repair::{
	checksum,
	Geometry,
	matches_tracks,
	Quality,
	Rejection,
	Repair,
	Snapshot,
	unchanged_crcs,
};
use std::{
	num::NonZeroU16,
	path::PathBuf,
};
use super::verify_track;
use tempfile::TempDir;



/// # CTDB Stride in Stereo Frames.
///
/// Ten sectors worth of stereo samples, i.e. `5880`.
const STRIDE:  NonZeroU16 = cdtoc::CtdbParitySettings::STRIDE;



#[derive(Clone, Copy)]
/// # Repair State.
///
/// This struct holds two track lists for determining repair eligibility.
pub(super) struct RepairState {
	/// # Tracks w/o State Files.
	unavailable: TrackNumSet,

	/// # Changed Tracks.
	refresh: TrackNumSet,
}

impl RepairState {
	#[must_use]
	/// # New Instance.
	pub(super) const fn new(unavailable: TrackNumSet, refresh: TrackNumSet) -> Self {
		Self { unavailable, refresh }
	}

	#[must_use]
	/// # Try to Repair Track?
	///
	/// Returns `true` if the track state is available and we're either
	/// resuming a rip or including this track specifically.
	const fn allows(&self, track: Track, opts: &RipOptions) -> bool {
		! self.unavailable.contains(track.number()) &&
		(opts.resume() || opts.tracks().contains(track.number()))
	}
}



#[repr(u8)]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
/// # Symbol Count.
///
/// This enum represents the two possible "npar" sizes supported by repair,
/// plus a third used only by some deconstructed unit tests.
enum SymbolCount {
	#[cfg(test)]
	/// # Four.
	Four = 4,

	/// # Eight.
	Eight = 8,

	/// # Sixteen.
	Sixteen = 16,
}



#[derive(Default)]
/// # Repair Outcome.
///
/// This struct represents the "result" of a repair pass.
pub(super) struct Outcome {
	/// # Temporary Directory.
	tmpdir: Option<TempDir>,

	/// # List of Repaired Tracks.
	repaired: TrackNumSet,
}

impl Outcome {
	/// # New.
	///
	/// Initialize a new temporary directory for repair.
	fn new() -> Option<Self> {
		let parent = cache_path(CACHE_SCRATCH).ok()?;
		match tempfile::Builder::new()
			.prefix(".repair")
			.tempdir_in(&parent)
		{
			Ok(tmpdir) => Some(Self { tmpdir: Some(tmpdir), repaired: TrackNumSet::new() }),
			Err(e) => {
				log!(@trace [parent] "Failed to create temporary directory: {e}");
				None
			},
		}
	}

	/// # Insert Repair.
	const fn insert_repair(&mut self, track: Track) {
		self.repaired.insert(track.number());
	}
}

impl Outcome {
	#[must_use]
	/// # Is Empty?
	///
	/// Returns `true` if there are no repairs.
	pub(super) const fn is_empty(&self) -> bool { self.repaired.is_empty() }

	#[must_use]
	/// # Repaired Track?
	///
	/// Returns `true` if the track was just repaired.
	pub(super) const fn repaired(&self, track: Track) -> bool {
		self.repaired.contains(track.number())
	}

	#[must_use]
	/// # Track Path.
	pub(super) fn track_path(&self, track: Track) -> Option<PathBuf> {
		self.tmpdir.as_ref().map(|v| v.path().join(format!("{}.wav", track.number())))
	}
}



/// # CTDB Repair Session Data.
///
/// This struct is used to hold the general repair/parity-related details for
/// the duration of the rip session.
pub(super) struct Session {
	/// # CTDB Entries w/ Parity.
	entries: Vec<Entry>,

	/// # Max Roots.
	///
	/// The largest symbol count among the entries.
	///
	/// TODO: this should probably be just come from the current `Entry`.
	max_roots: SymbolCount,

	/// # Last Repair Details.
	///
	/// If only the guard windows were read, we'll want to recheck the
	/// correction.
	last_repair: Option<(u64, Repair)>,
}

impl Session {
	#[expect(clippy::option_if_let_else, reason = "Absolutely not. Haha.")]
	/// # New Instance.
	///
	/// This method performs and parses a CTDB lookup and fetches the relevant
	/// parity data, if any.
	///
	/// If repair is disabled, the lookup fails, or no parity records exist,
	/// `None` is returned.
	pub(super) fn new(toc: &Toc, opts: &RipOptions) -> Option<Self> {
		// Skip completely if repair isn't in the cards.
		if ! opts.ctdb_repair() { return None; }

		if let Some(entries) = Entry::lookup(toc, opts) {
			let mut max_roots = SymbolCount::Eight;
			let mut min = NonZeroU16::MAX;
			let mut max = NonZeroU16::MIN;
			for e in &entries {
				let confidence = e.confidence();
				if confidence < min { min = confidence; }
				if confidence > max { max = confidence; }
				if
					matches!(max_roots, SymbolCount::Eight) &&
					e.reference().npar().get() == 16
				{
					max_roots = SymbolCount::Sixteen;
				}
			}

			log!(
				@debug
				"Found {} with confidence of {}.",
				entries.len().nice_inflect("potential parity record", "potential parity records"),
				core::fmt::from_fn(|f|
					if min == max { write!(f, "{min}") }
					else { write!(f, "{min}..={max}") }
				),
			);

			Some(Self {
				entries,
				max_roots,
				last_repair: None,
			})
		}
		else {
			log!(@debug "No potential parity records were found.");
			None
		}
	}

	/// # Attempt Repair.
	///
	/// Validate and publish the currently saved evidence, if possible.
	pub(super) fn check(
		&mut self,
		toc: &Toc,
		opts: &RipOptions,
		killed: KillSwitch,
		mode: RepairState,
	) -> Outcome {
		if killed.killed() { return Outcome::default(); }
		run_inner(self, toc, opts, killed, mode).unwrap_or_default()
	}

	#[must_use]
	/// # Max Roots.
	///
	/// Return the maximum symbol count among the entries. This should always
	/// be eight or sixteen.
	const fn max_roots(&self) -> SymbolCount { self.max_roots }
}



/// One consistent, contiguous audio image from the saved track states.
struct Audio {
	/// Interleaved 16-bit left and right audio words.
	pcm: Vec<u16>,

	/// Recovery evidence for each stereo frame.
	quality: Vec<Quality>,

	/// Starts of the local tracks, followed by audio lead-out.
	boundaries: Vec<usize>,

	/// Audio tracks with no saved evidence.
	missing: usize,

	/// Positions restored using agreeing overreads from adjacent tracks.
	overlap_changes: Vec<usize>,
}

impl Audio {
	#[expect(clippy::too_many_lines, reason = "TODO.")]
	/// Assemble INDEX 01 through audio lead-out. RipState has already applied
	/// the drive offset. For unread boundaries, reuse strong adjacent overreads.
	fn load(
		toc: &Toc,
		opts: &RipOptions,
		lengths: &[usize],
		mode: RepairState,
		killed: KillSwitch,
	) -> Option<Self> {
		let frames = lengths.iter().sum();
		let mut pcm = Vec::new();
		let mut quality = Vec::new();

		if pcm.try_reserve_exact(2 * frames).is_err() {
			let capacity = 2 * frames;
			log!(@trace [capacity] "CTDB Repair: failed to reserve memory for PCM data.");
			return None;
		}
		if quality.try_reserve_exact(frames).is_err() {
			let capacity = 2 * frames;
			log!(@trace [capacity] "CTDB Repair: failed to reserve memory for quality data.");
			return None;
		}

		let mut boundaries = Vec::with_capacity(lengths.len() + 1);
		let mut missing = 0;
		let mut overlaps = Vec::new();
		let rereads = opts.rereads();
		let trim_end = usize::from(STRIDE.get()) + frames % usize::from(STRIDE.get());
		let min_conf = opts.confidence();

		for (idx, (track, &len)) in toc.audio_tracks().zip(lengths).enumerate() {
			if killed.killed() { return None; }

			let start = quality.len();
			boundaries.push(start);

			let state =
				if mode.allows(track, opts) {
					RipState::new(
						toc,
						track,
						&opts.with_resume(true).with_reset(false),
					).ok()?
				}
				else {
					missing += 1;
					pcm.resize(pcm.len() + 2 * len, 0);
					quality.resize(start + len, Quality::Erasure);
					continue;
				};

			let samples = state.track_slice();
			if samples.len() != len {
				std::hint::cold_path();
				log!(
					@trace [track.number()]
					"CTDB Repair: saved track sample length ({}) differs from TOC ({len}).",
					samples.len(),
				);
				return None;
			}

			let (ar, ctdb) = verify_track(track, &state);
			let trusted_ar = ar.is_some_and(|(a, b)| a.max(b) >= min_conf);
			let trusted_ctdb = ctdb.is_some_and(|confidence| confidence >= u16::from(min_conf));
			for (at, sample) in samples.iter().enumerate() {
				pcm.extend_from_slice(sample.as_pair().as_slice());

				let ar_margin = 5 * usize::from(SAMPLES_PER_SECTOR) + 1;
				let in_ar =
					(idx != 0 || at >= ar_margin) &&
					(idx + 1 != lengths.len() || at + ar_margin < len);
				let ctdb_left =
					if idx == 0 { usize::from(STRIDE.get()) * 2 }
					else { usize::from(STRIDE.get()) };
				let ctdb_right =
					if idx + 1 == lengths.len() { trim_end + usize::from(STRIDE.get()) }
					else { usize::from(STRIDE.get()) };
				let in_ctdb = at >= ctdb_left && at + ctdb_right < len;
				quality.push(
					if (trusted_ar && in_ar) || (trusted_ctdb && in_ctdb) { Quality::Trusted }
					else if sample.is_bad() || matches!(sample, RipSample::Lead) { Quality::Erasure }
					else if sample.is_likely(rereads) { Quality::Likely }
					else { Quality::Weak }
				);
			}

			let padded = state.rip_slice();
			let padding = (padded.len() - len) / 2;
			for (at, sample) in padded[..padding].iter()
				.enumerate()
				.chain(padded[padding + len..].iter().enumerate().map(|(at, s)| (at + padding + len, s)))
			{
				if
					let Some(frame) = (start + at).checked_sub(padding) &&
					frame < frames &&
					matches!(sample, RipSample::Maybe(_)) && sample.is_likely(rereads)
				{
					overlaps.push((frame, sample.as_array()));
				}
			}
		}
		boundaries.push(quality.len());

		let mut overlap_changes = Vec::new();
		overlaps.sort_unstable_by_key(|&(frame, _)| frame);
		for candidates in overlaps.chunk_by(|a, b| a.0 == b.0) {
			let (frame, bytes) = candidates[0];
			// Keep alternate reads inside the region every supported
			// alignment can verify before exporting the reconstructed copy.
			if
				frame >= 2 * usize::from(STRIDE.get()) &&
				frame + trim_end + usize::from(STRIDE.get()) < frames &&
				quality[frame] == Quality::Erasure &&
				candidates.iter().all(|&(_, x)| x == bytes)
			{
				if pcm_frame([pcm[2 * frame], pcm[2 * frame + 1]]) != bytes {
					overlap_changes.push(frame);
				}
				pcm[2 * frame] = u16::from_le_bytes([bytes[0], bytes[1]]);
				pcm[2 * frame + 1] = u16::from_le_bytes([bytes[2], bytes[3]]);
				quality[frame] = Quality::Likely;
			}
		}

		Some(Self { pcm, quality, boundaries, missing, overlap_changes })
	}
}



#[expect(clippy::cast_possible_truncation, reason = "False positive.")]
/// Install a unique verified repair at the normal rip paths.
fn run_inner(
	session: &mut Session,
	toc: &Toc,
	opts: &RipOptions,
	killed: KillSwitch,
	mode: RepairState,
) -> Option<Outcome> {
	let lengths: Vec<usize> = toc.audio_tracks()
		.map(|track| track.duration().samples() as usize)
		.collect();
	let frames = toc.duration().samples() as usize;
	let Some(geometry) = Geometry::new(frames) else {
		log!(@trace [frames] "CTDB Repair: unsupported Geometry length.");
		return None;
	};
	let entries = session.entries.as_slice();

	if ! toc.audio_tracks().any(|track|
		mode.allows(track, opts) &&
		state_path(toc, track).is_ok_and(|path| path.is_file())
	) {
		log!(@trace "CTDB Repair: no saved audio to assess.");
		return None;
	}

	let audio = Audio::load(toc, opts, &lengths, mode, killed)?;
	if audio.missing != 0 {
		log!(
			@trace
			"CTDB Repair: {} no saved state.",
			audio.missing.nice_inflect("audio track has", "audio tracks have"),
		);
	}

	let previous = session.last_repair.as_ref().and_then(|(id, repair)| {
		let entry = entries.iter().find(|entry| entry.id() == *id)?;
		let window = geometry.window(repair.offset);
		(
			checksum(&audio.pcm, window.clone(), &repair.corrections) == entry.disc_checksum() &&
			matches_tracks(&audio.pcm, entry, window, repair.offset, &repair.corrections)
		)
			.then(|| (entry, repair.clone()))
	});
	let (entry, repair) =
		if let Some(candidate) = previous { candidate }
		else {
			let crcs = unchanged_crcs(&audio.pcm, geometry, killed);
			let already_verified = crcs.iter().find_map(|&(offset, crc)| {
				entries.iter().find_map(|e|
					if
						e.disc_checksum() == crc &&
						matches_tracks(&audio.pcm, e, geometry.window(offset), offset, &[])
					{
						Some((offset, e))
					}
					else { None }
				)
			});
			if let Some((offset, entry)) = already_verified {
				(entry, Repair { offset, corrections: Vec::new() })
			}
			else {
				let snapshot = Snapshot::new(
					geometry,
					&audio.pcm,
					&audio.quality,
					session.max_roots(),
					killed,
				)?;
				if let Some(candidate) = find_repair(&snapshot, entries, killed) {
					candidate
				}
				else { return Some(Outcome::default()); }
			}
		};
	let window = geometry.window(repair.offset);
	let outside = audio.quality[..window.start].iter()
		.chain(&audio.quality[window.end..])
		.filter(|&&q| matches!(q, Quality::Weak | Quality::Erasure))
		.count();
	if outside != 0 {
		log!(
			@trace
			"CTDB Repair: {} lie outside verified coverage.",
			outside.nice_inflect("uncertain stereo frame", "uncertain stereo frames"),
		);
	}

	let res = output::publish(
		toc,
		killed,
		&audio,
		&repair,
		window,
		entry.confidence().get(),
		mode.refresh,
	)?;

	log!(
		@trace
		"CTDB Repair: verified {} at offset {:+} frames.",
		repair.corrections.len().nice_inflect("corrected channel word", "corrected channel words"),
		repair.offset,
	);
	// let coverage = track_coverage(toc, opts, &audio, window);
	session.last_repair = Some((entry.id(), repair));
	Some(res)
	//Some(Outcome { tracks, coverage, confidence: entry.confidence().get() })
}

/// Evaluate eligible parity records and require agreement on the corrected PCM.
fn find_repair<'a>(
	snapshot: &Snapshot<'_>,
	entries: &'a [Entry],
	killed: KillSwitch,
) -> Option<(&'a Entry, Repair)> {
	let mut verified: Option<(&Entry, Repair)> = None;
	let mut ambiguous = false;
	for entry in entries {
		if killed.killed() { return None; }

		let parity = entry.parity_data();
		let repair = match snapshot.find(entry, parity, killed) {
			Ok(repair) => repair,
			Err(Rejection::Cancelled) => return None,
			Err(reason) => {
				ambiguous |= matches!(reason, Rejection::Ambiguous);
				continue;
			},
		};

		if repair.corrections.is_empty() { return Some((entry, repair)); }

		if let Some((_, current)) = &verified {
			ambiguous |= current.corrections != repair.corrections;
		}
		else { verified = Some((entry, repair)); }
	}

	if ambiguous {
		log!(@warn "Parity corrections are too ambiguous to apply.");
		return None;
	}

	verified
}

/// Encode one stereo frame in WAV byte order.
const fn pcm_frame(words: [u16; 2]) -> [u8; 4] {
	let [a, b] = words[0].to_le_bytes();
	let [c, d] = words[1].to_le_bytes();
	[a, b, c, d]
}

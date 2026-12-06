/*!
# Rip Rip Hooray: Repair!
*/

mod lookup;
mod repair;
mod rs;



use crate::{
	cache_path,
	CACHE_SCRATCH,
	KillSwitch,
	macros::log,
	track_path,
	RipOptions,
	RipSample,
	RipState,
	SAMPLES_PER_SECTOR,
};
use cdtoc::{
	CtdbParitySettings,
	Toc,
	Track,
	TrackNumSet,
};
use dactyl::traits::NiceInflection;
use lookup::Entry;
use repair::{
	Geometry,
	Quality,
	Repair,
	Snapshot,
};
pub(crate) use repair::RepairError;
use std::{
	fs::File,
	range::legacy::Range,
	num::NonZeroU16,
	path::{
		Path,
		PathBuf,
	},
};
use super::verify_track;
use tempfile::TempDir;



/// # CTDB Stride in Stereo Frames.
///
/// Ten sectors worth of stereo samples, i.e. `5880`.
const STRIDE:  NonZeroU16 = CtdbParitySettings::STRIDE;



#[derive(Default)]
/// # Repair Outcome.
///
/// This struct represents the "result" of a repair pass.
pub(super) struct RepairResult {
	/// # Temporary Directory.
	tmpdir: Option<TempDir>,

	/// # List of Repaired Tracks.
	repaired: TrackNumSet,
}

impl RepairResult {
	#[must_use]
	/// # New.
	///
	/// Initialize a new temporary directory for repair.
	fn new(
		toc: &Toc,
		killed: KillSwitch,
		audio: &Audio,
		repair: &Repair,
		window: Range<usize>,
		refresh: TrackNumSet,
	) -> Option<Self> {
		let parent = cache_path(CACHE_SCRATCH).ok()?;
		let mut res = match tempfile::Builder::new()
			.prefix(".repair")
			.tempdir_in(&parent)
		{
			Ok(tmpdir) => Self { tmpdir: Some(tmpdir), repaired: TrackNumSet::new() },
			Err(e) => {
				log!(@trace [parent] "Failed to create temporary directory: {e}");
				return None;
			},
		};

		let mut patches = repair.corrections().iter().peekable();
		for (idx, track) in toc.audio_tracks().enumerate() {
			if killed.killed() || audio.boundaries.len() <= idx { return None; }

			let start = audio.boundaries[idx];
			let end = audio.boundaries[idx + 1];

			// Skip existing exports already matching the "repaired" state.
			let changed =
				refresh.contains(track.number()) ||
				patches.peek().is_some_and(|&&(at, _)| at < end * 2) ||
				audio.overlap_changes.get(audio.overlap_changes.partition_point(|&at| at < start))
					.is_some_and(|&at| at < end);
			let covered = start.max(window.start)..end.min(window.end);
			if covered.is_empty() { continue; }
			if
				! changed &&
				{
					let source = &audio.pcm[2 * covered.start..2 * covered.end];
					track_path(toc, track).is_ok_and(
						|v| matches_wave(&v, end - start, covered.start - start, source).unwrap_or(false)
					)
				}
			{ continue; }

			// Generate and save a repaired wave file.
			let src = res.track_path(track)?;
			let frames = audio.pcm[2 * start..2 * end].as_chunks::<2>().0
				.iter()
				.enumerate()
				.map(|(i, words)| {
					let mut frame = *words;
					for (channel, word) in frame.iter_mut().enumerate() {
						if let Some(next_patch) = patches.next_if(|&&(at, _)| at == 2 * (start + i) + channel) {
							*word ^= next_patch.1;
						}
					}
					pcm_frame(frame)
				});
			crate::rip::data::write_wave(&src, frames).ok()?;
			res.insert_repair(track);
		}

		// Return it if we got it!
		if res.is_empty() {
			log!(@trace "No tracks needed to be repaired.");
			None
		}
		else { Some(res) }
	}

	/// # Insert Repair.
	const fn insert_repair(&mut self, track: Track) {
		self.repaired.insert(track.number());
	}
}

impl RepairResult {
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
pub(super) struct RepairSession {
	/// # CTDB Entries w/ Parity.
	entries: Vec<Entry>,

	/// # Max Roots.
	///
	/// The largest symbol count among the entries.
	max_roots: SymbolCount,

	/// # Last Error.
	///
	/// This holds the last error returned by `RepairSession::check`, if any.
	error: Option<RepairError>,
}

impl RepairSession {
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
				min = NonZeroU16::min(min, confidence);
				max = NonZeroU16::max(max, confidence);
				max_roots = SymbolCount::max(max_roots, SymbolCount::from_entry(e));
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
				error: None,
			})
		}
		else {
			log!(@debug "No potential parity records were found.");
			None
		}
	}

	#[expect(clippy::cast_possible_truncation, reason = "False positive.")]
	#[must_use]
	/// # Attempt Repair.
	///
	/// Validate and publish the currently saved evidence, if possible.
	pub(super) fn check(
		&mut self,
		toc: &Toc,
		opts: &RipOptions,
		killed: KillSwitch,
		refresh: TrackNumSet,
	) -> Option<RepairResult> {
		log!(@debug "Attempting automatic repair.");

		let frames = toc.duration().samples() as usize;
		let Some(geometry) = Geometry::new(frames) else {
			log!(@trace [frames] "Unsupported repair geometry length.");
			return None;
		};
		let entries = self.entries.as_slice();
		let audio = Audio::load(toc, opts, frames, killed)?;

		// Look for a match and calculate the repairs.
		let snapshot = Snapshot::new(
			geometry,
			&audio.pcm,
			&audio.quality,
			self.max_roots(),
			killed,
		)?;
		let (entry, repair) = match find_repair(&snapshot, entries, killed) {
			Ok(v) => v,
			Err(e) => {
				self.error.replace(e);
				return None;
			},
		};

		// Try to put it all together!
		let res = RepairResult::new(
			toc,
			killed,
			&audio,
			&repair,
			geometry.window(repair.offset()),
			refresh,
		)?;

		// Quick log.
		let offset = repair.offset();
		let entry_id = entry.id();
		log!(
			@trace [offset, entry_id]
			"Tentatively verified {}.",
			repair.corrections().len().nice_inflect("corrected channel word", "corrected channel words"),
		);

		// Return it.
		Some(res)
	}

	#[must_use]
	/// # Repair Error.
	///
	/// Return the most advanced error returned during repair checks, if any,
	/// and not just a user abort.
	pub(super) const fn error(&self) -> Option<RepairError> {
		if let Some(v) = self.error && ! matches!(v, RepairError::Canceled) {
			Some(v)
		}
		else { None }
	}

	#[must_use]
	/// # Parity Exists?
	///
	/// Perform a standalone CTDB lookup, returning the number of qualifying
	/// entries, if any.
	pub(super) fn parity_exists(toc: &Toc, opts: &RipOptions) -> bool {
		Entry::lookup(toc, opts).is_some()
	}

	#[must_use]
	/// # Max Roots.
	///
	/// Return the maximum symbol count among the entries. This should always
	/// be eight or sixteen.
	const fn max_roots(&self) -> SymbolCount { self.max_roots }
}



/// # Audio Image.
///
/// This struct holds one consistent, contiguous audio image from the saved
/// track states.
struct Audio {
	/// # Interleaved 16-bit Left/Right Audio Words.
	pcm: Vec<u16>,

	/// # Recovery Evidence for Each Stereo Frame.
	quality: Vec<Quality>,

	/// # Starts of the Local Tracks.
	///
	/// The audio leadout is stored at the end.
	boundaries: Vec<usize>,

	/// # Positions Restored From Adjacent Track Reads.
	overlap_changes: Vec<usize>,
}

impl Audio {
	#[expect(clippy::cast_possible_truncation, reason = "False positive.")]
	#[must_use]
	/// # New Instance.
	///
	/// Assemble INDEX 01 through audio lead-out. (RipState has already applied
	/// the drive offset.) For unread boundaries, reuse strong adjacent
	/// overreads.
	fn load(
		toc: &Toc,
		opts: &RipOptions,
		frames: usize,
		killed: KillSwitch,
	) -> Option<Self> {
		let mut pcm = Vec::new();
		if pcm.try_reserve_exact(2 * frames).is_err() {
			let capacity = 2 * frames;
			log!(@trace [capacity] "Failed to reserve memory for PCM repair data.");
			return None;
		}

		let mut quality = Vec::new();
		if quality.try_reserve_exact(frames).is_err() {
			let capacity = 2 * frames;
			log!(@trace [capacity] "Failed to reserve memory for quality repair data.");
			return None;
		}

		let mut boundaries = Vec::with_capacity(toc.audio_len() + 1);
		let mut overlaps = Vec::new();
		let trim_end = usize::from(STRIDE.get()) + frames % usize::from(STRIDE.get());
		let min_conf = opts.confidence();

		for (idx, track) in toc.audio_tracks().enumerate() {
			if killed.killed() { return None; }

			let len = track.duration().samples() as usize;
			let start = quality.len();
			boundaries.push(start);

			let state = RipState::new(toc, track, &opts.preserve_data()).ok()?;
			let samples = state.track_slice();

			// This should never happen.
			if samples.len() != len {
				std::hint::cold_path();
				log!(
					@trace [track.number()]
					"Bug: state sample length ({}) differs from TOC ({len}); aborting repair.",
					samples.len(),
				);
				return None;
			}

			let (ar, ctdb) = verify_track(track, &state, true);
			let trusted_ar = ar.is_some_and(|(a, b)| a.max(b) >= min_conf);
			let trusted_ctdb = ctdb.is_some_and(|confidence| confidence >= u16::from(min_conf));
			for (at, sample) in samples.iter().enumerate() {
				pcm.extend_from_slice(sample.as_pair().as_slice());

				let ar_margin = 5 * usize::from(SAMPLES_PER_SECTOR) + 1;
				let in_ar =
					(idx != 0 || at >= ar_margin) &&
					(idx + 1 != toc.audio_len() || at + ar_margin < len);
				let ctdb_left =
					if idx == 0 { usize::from(STRIDE.get()) * 2 }
					else { usize::from(STRIDE.get()) };
				let ctdb_right =
					if idx + 1 == toc.audio_len() { trim_end + usize::from(STRIDE.get()) }
					else { usize::from(STRIDE.get()) };
				let in_ctdb = at >= ctdb_left && at + ctdb_right < len;
				quality.push(
					if (trusted_ar && in_ar) || (trusted_ctdb && in_ctdb) { Quality::Trusted }
					else if sample.is_bad() || matches!(sample, RipSample::Lead) { Quality::Erasure }
					else if sample.is_likely(opts.rereads()) { Quality::Likely }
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
					matches!(sample, RipSample::Maybe(_)) && sample.is_likely(opts.rereads())
				{
					overlaps.push((frame, sample.as_array()));
				}
			}
		}
		boundaries.push(quality.len());

		let overlap_changes = overlap_changes(
			frames,
			trim_end,
			overlaps,
			&mut pcm,
			&mut quality,
		)?;

		Some(Self { pcm, quality, boundaries, overlap_changes })
	}
}



#[repr(u8)]
#[derive(Debug, Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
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

impl SymbolCount {
	#[must_use]
	/// # From CTDB Lookup Entry.
	const fn from_entry(e: &Entry) -> Self {
		Self::from_parity_settings(e.reference())
	}


	#[must_use]
	/// # From CTDB Parity Settings.
	const fn from_parity_settings(settings: &CtdbParitySettings) -> Self {
		match settings {
			CtdbParitySettings::Npar8(_) => Self::Eight,
			CtdbParitySettings::Npar16(_) => Self::Sixteen,
		}
	}

	#[must_use]
	/// # Max (const).
	const fn max(a: Self, b: Self) -> Self {
		if (a as u8) < (b as u8) { b }
		else { a }
	}
}



/// # Find Repair.
///
/// Evaluate eligible parity records and require agreement on the corrected PCM.
fn find_repair<'a>(
	snapshot: &Snapshot<'_>,
	entries: &'a [Entry],
	killed: KillSwitch,
) -> Result<(&'a Entry, Repair), RepairError> {
	let mut err = RepairError::Alignment;
	let mut verified: Option<(&Entry, Repair)> = None;
	let mut ambiguous = false;

	// Look for all matches, starting with the best.
	for entry in entries {
		if killed.killed() { return Err(RepairError::Canceled); }

		let parity = entry.parity_data();
		let repair = match snapshot.find(entry, parity, killed) {
			Ok(repair) => repair,

			// Note but defer ambiguous errors until the end.
			Err(RepairError::Ambiguous) => {
				ambiguous = true;
				continue;
			},

			// Honor user aborts immediately.
			Err(RepairError::Canceled) => return Err(RepairError::Canceled),

			// Note other errors (if farther along than we've seen) but
			// keep on looking.
			Err(e) => {
				err = std::cmp::max(err, e);
				continue;
			},
		};

		// Direct hit!
		if repair.corrections().is_empty() { return Ok((entry, repair)); }

		// If there was a previous match and it has different corrections than
		// this one, note the ambiguity but continue the search.
		if let Some((_, current)) = &verified {
			if current.corrections() != repair.corrections() {
				let syndrome = entry.reference().syndrome();
				log!(
					@trace [syndrome]
					"Found conflicting parity candidate: entry {}, confidence {}, corrections {}.",
					entry.id(),
					entry.confidence(),
					repair.corrections().len(),
				);
				ambiguous = true;
			}
		}
		// Store this match for future comparison and/or return.
		else {
			let syndrome = entry.reference().syndrome();
			log!(
				@trace [syndrome]
				"Found parity candidate: entry {}, confidence {}, corrections {}.",
				entry.id(),
				entry.confidence(),
				repair.corrections().len(),
			);
			verified = Some((entry, repair));
		}
	}

	if ambiguous {
		log!(@warn "Parity corrections are too ambiguous to apply.");
		return Err(RepairError::Ambiguous);
	}

	verified.ok_or(err)
}

/// # Matches WAV?
///
/// Confirm a a previously-exported WAV contains the verified slice before
/// skipping the repair process for it.
fn matches_wave(path: &Path, frames: usize, start: usize, pcm: &[u16]) -> Option<bool> {
	use crate::rip::data::WAVE_HEADER;
	use std::io::{
		Read,
		Seek,
		SeekFrom,
	};

	let mut wav = File::open(path).ok()?;

	// Parse the header.
	let mut header = [0; WAVE_HEADER.len()];
	wav.read_exact(&mut header).ok()?;
	let data_len = u32::try_from(frames * 4).ok()?;
	if header[..4] != WAVE_HEADER[..4] || header[8..40] != WAVE_HEADER[8..40] ||
		header[40..] != data_len.to_le_bytes() ||
		wav.metadata().ok()?.len() != u64::from(data_len) + header.len() as u64
	{
		return Some(false);
	}

	// Seek to the start of the data.
	i64::try_from(start * 4)
		.ok()
		.and_then(|v| wav.seek(SeekFrom::Current(v)).ok())?;

	// Double-check the data matches what we're expecting!
	let mut bytes = [0; 16_384];
	for block in pcm.chunks(bytes.len() / 2) {
		let bytes = &mut bytes[..block.len() * 2];
		wav.read_exact(bytes).ok()?;
		if ! bytes.as_chunks::<2>().0.iter().zip(block).all(|(&got, &word)| got == word.to_le_bytes()) {
			return Some(false);
		}
	}

	Some(true)
}

#[must_use]
/// # Audio Overlap Changes.
///
/// Calculate the overlap changes for the audio, tweaking PCM and quality
/// assessments accordingly.
fn overlap_changes(
	frames: usize,
	trim_end: usize,
	mut overlaps: Vec<(usize, [u8; 4])>,
	pcm: &mut [u16],
	quality: &mut [Quality],
) -> Option<Vec<usize>> {
	let mut overlap_changes = Vec::new();
	overlaps.sort_unstable_by_key(|&(frame, _)| frame);

	for candidates in overlaps.chunk_by(|a, b| a.0 == b.0) {
		let (frame, bytes) = candidates[0];

		// Keep alternate reads inside the region every supported
		// alignment can verify before exporting the reconstructed copy.
		if
			frame >= 2 * usize::from(STRIDE.get()) &&
			frame + trim_end + usize::from(STRIDE.get()) < frames &&
			matches!(quality.get(frame).copied(), Some(Quality::Erasure)) &&
			candidates.iter().all(|&(_, x)| x == bytes)
		{
			if 2 * frame + 1 < pcm.len() { return None; }
			if pcm_frame([pcm[2 * frame], pcm[2 * frame + 1]]) != bytes {
				overlap_changes.push(frame);
			}
			pcm[2 * frame] = u16::from_le_bytes([bytes[0], bytes[1]]);
			pcm[2 * frame + 1] = u16::from_le_bytes([bytes[2], bytes[3]]);
			quality[frame] = Quality::Likely;
		}
	}

	Some(overlap_changes)
}

#[must_use]
/// # Convert Stereo Frame to PCM Bytes.
const fn pcm_frame(words: [u16; 2]) -> [u8; 4] {
	let [a, b] = words[0].to_le_bytes();
	let [c, d] = words[1].to_le_bytes();
	[a, b, c, d]
}

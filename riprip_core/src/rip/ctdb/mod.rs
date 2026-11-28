/*!
# Rip Rip Hooray: Repair!
*/

mod lookup;
pub(super) mod output;
mod repair;
mod rs;



use crate::{
	KillSwitch,
	RipOptions,
	RipSample,
	RipState,
	SAMPLES_PER_SECTOR,
	SavedRips,
	state_path,
};
use cdtoc::{
	Toc,
	Track,
};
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
	collections::BTreeMap,
	ops::Range,
};
use super::verify_track;



/// # CTDB Stride in Stereo Frames.
///
/// Ten sectors worth of stereo samples, i.e. `5880`.
const STRIDE:  NonZeroU16 = cdtoc::CtdbParitySettings::STRIDE;



#[derive(Clone, Copy)]
/// The caller's authorization to install verified repairs.
pub(super) enum Mode<'a> {
	/// Publish verified results, excluding stale states from this rip.
	Repair {
		/// Selected tracks with unavailable or stale state files.
		unavailable: &'a [u8],
		/// Tracks whose outside-window drive observations changed.
		refresh: &'a [u8],
	},
}

impl Mode<'_> {
	/// Choose sources consistent with the normal rip's resume setting.
	fn allows(self, track: Track, opts: &RipOptions) -> bool {
		match self {
			Self::Repair { unavailable, .. } =>
				! unavailable.contains(&track.number()) &&
				(opts.resume() || opts.tracks().any(|n| n == track.number())),
		}
	}
}



#[derive(Clone)]
/// Confirmed coverage for one track, in drive-corrected disc coordinates.
pub(super) struct Coverage {
	/// Track samples reachable by the current drive.
	track: Range<i32>,

	/// The interval confirmed by CTDB.
	verified: Range<i32>,

	/// Reachable guard samples still needing physical evidence.
	pub(super) needs_reads: bool,

	/// Verified PCM and the remaining drive evidence.
	pub(super) quality: super::TrackQuality,
}

impl Coverage {
	/// Whether a sample belongs to this track and lies in a guard window.
	pub(super) fn needs_sample(&self, position: i32) -> bool {
		self.track.contains(&position) && !self.verified.contains(&position)
	}
}



/// Publication and the work that can be skipped after the verification.
#[derive(Default)]
pub(super) struct Outcome {
	/// WAVs installed from the verified snapshot.
	pub(super) tracks: SavedRips,

	/// Sample coverage of the accepted snapshot.
	pub(super) coverage: BTreeMap<u8, Coverage>,

	/// Confidence of the accepted reference.
	pub(super) confidence: u16,
}



/// Keep lookup results and downloads for one rip so successive passes reuse them.
pub(super) struct Session {
	/// Compatible records from the first lookup.
	entries: Option<Vec<lookup::Entry>>,
	/// Download results retained for this rip.
	parity: BTreeMap<u64, Result<Vec<u16>, String>>,
	/// Recheck the previous correction if only the guard windows were read.
	last_repair: Option<(u64, Repair)>,
}

impl Session {
	/// Start an independent CTDB session for the current disc.
	pub(super) const fn new() -> Self {
		Self { entries: None, parity: BTreeMap::new(), last_repair: None }
	}

	/// Validate and publish the currently saved evidence, if possible.
	pub(super) fn check(
		&mut self,
		toc: &Toc,
		opts: &RipOptions,
		killed: KillSwitch,
		mode: Mode<'_>,
	) -> Outcome {
		if killed.killed() { return Outcome::default(); }
		match run_inner(self, toc, opts, killed, mode) {
			Ok(outcome) => outcome,
			Err(message) => {
				eprintln!("CTDB repair — {message}");
				Outcome::default()
			},
		}
	}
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
	/// Assemble INDEX 01 through audio lead-out. RipState has already applied
	/// the drive offset. For unread boundaries, reuse strong adjacent overreads.
	fn load(
		toc: &Toc,
		opts: &RipOptions,
		lengths: &[usize],
		mode: Mode<'_>,
		killed: KillSwitch,
	) -> Result<Self, String> {
		let frames = lengths.iter().sum();
		let mut pcm = Vec::new();
		let mut quality = Vec::new();
		pcm.try_reserve_exact(2 * frames).map_err(|_| "not enough memory for disc PCM")?;
		quality.try_reserve_exact(frames).map_err(|_| "not enough memory for read quality")?;
		let mut boundaries = Vec::with_capacity(lengths.len() + 1);
		let mut missing = 0;
		let mut overlaps = Vec::new();
		let rereads = opts.rereads();
		let trim_end = usize::from(STRIDE.get()) + frames % usize::from(STRIDE.get());
		let min_conf = opts.confidence();

		for (idx, (track, &len)) in toc.audio_tracks().zip(lengths).enumerate() {
			if killed.killed() { return Err("calculation cancelled".into()); }

			let start = quality.len();
			boundaries.push(start);

			let state = if mode.allows(track, opts) {
				RipState::new(
					toc,
					track,
					&opts.with_resume(true).with_reset(false),
				).map_err(|err| err.to_string())?
			}
			else {
				missing += 1;
				pcm.resize(pcm.len() + 2 * len, 0);
				quality.resize(start + len, Quality::Erasure);
				continue;
			};

			let samples = state.track_slice();
			if samples.len() != len { return Err("saved track length differs from the disc".into()); }
			let (ar, ctdb) = verify_track(track, &state);
			let trusted_ar = ar.is_some_and(|(a, b)| a.max(b) >= min_conf);
			let trusted_ctdb = ctdb.is_some_and(|confidence| confidence >= u16::from(min_conf));
			for (at, sample) in samples.iter().enumerate() {
				pcm.extend_from_slice(sample.as_pair().as_slice());

				let ar_margin = 5 * usize::from(SAMPLES_PER_SECTOR) + 1;
				let in_ar =
					(idx != 0 || at >= ar_margin) &&
					(idx + 1 != lengths.len() || at + ar_margin < len);
				let ctdb_left = if idx == 0 { usize::from(STRIDE.get()) * 2 } else { usize::from(STRIDE.get()) };
				let ctdb_right = if idx + 1 == lengths.len() { trim_end + usize::from(STRIDE.get()) } else { usize::from(STRIDE.get()) };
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

		Ok(Self { pcm, quality, boundaries, missing, overlap_changes })
	}
}



/// Install a unique verified repair at the normal rip paths.
fn run_inner(
	session: &mut Session,
	toc: &Toc,
	opts: &RipOptions,
	killed: KillSwitch,
	mode: Mode<'_>,
) -> Result<Outcome, String> {
	let lengths: Vec<_> = toc.audio_tracks().map(|track| {
		usize::try_from(track.duration().samples()).map_err(|_| "unsupported track length")
	}).collect::<Result<_, _>>()?;
	let frames = lengths.iter().try_fold(0_usize, |sum, &len| sum.checked_add(len))
		.ok_or("unsupported audio length")?;
	let geometry = Geometry::new(frames).ok_or("unsupported audio length")?;
	let minimum = u16::from(opts.confidence());
	if session.entries.is_none() {
		session.entries = Some(Vec::new());
		let mut entries = lookup::lookup(toc, &lengths)
			.ok_or("no lookup data")?;
		let available = entries.iter().filter(|entry| entry.parity_url().is_some()).count();
		let low = entries.iter().filter(|e| e.confidence().get() < minimum && e.parity_url().is_some()).count();
		eprintln!("CTDB repair — {available} compatible records advertise parity, {low} below confidence {minimum}");
		entries.retain(|entry| entry.confidence().get() >= minimum);
		if entries.is_empty() { return Err(format!("no CTDB records at confidence {minimum} or higher")); }
		session.entries = Some(entries);
	}
	let Some(entries) = session.entries.as_deref().filter(|entries| !entries.is_empty())
	else { return Ok(Outcome::default()); };
	if !toc.audio_tracks().any(|track| {
		mode.allows(track, opts) &&
			state_path(toc, track).is_ok_and(|path| path.is_file())
	}) {
		let max = entries.iter()
			.filter(|entry| entry.parity_url().is_some())
			.map(|entry| entry.reference().npar().get())
			.max()
			.unwrap_or(0);
		return Err(format!("no saved audio to assess. At most {max} parity rows are advertised, with {} unread frames per lane",
			geometry.rows()));
	}

	let audio = Audio::load(toc, opts, &lengths, mode, killed)?;
	if audio.missing != 0 {
		eprintln!("CTDB repair — {} audio tracks have no saved state", audio.missing);
	}
	let max_roots = entries.iter()
		.filter(|e|
			e.parity_url().is_some() &&
			! session.parity.get(&e.id()).is_some_and(Result::is_err)
		)
		.map(|e| usize::from(e.reference().npar().get()))
		.max()
		.unwrap_or(0);
	let previous = session.last_repair.as_ref().and_then(|(id, repair)| {
		let entry = entries.iter().find(|entry| entry.id() == *id)?;
		let window = geometry.window(repair.offset);
		(checksum(&audio.pcm, window.clone(), &repair.corrections) == entry.disc_checksum() &&
			matches_tracks(&audio.pcm, entry, window, repair.offset, &repair.corrections))
			.then(|| (entry, repair.clone()))
	});
	let (entry, repair) = if let Some(candidate) = previous {
		candidate
	}
	else {
		let crcs = unchanged_crcs(&audio.pcm, geometry, killed);
		let already_verified = crcs.iter().find_map(|&(offset, crc)| {
			entries.iter().find(|e| e.disc_checksum() == crc &&
				matches_tracks(&audio.pcm, e, geometry.window(offset), offset, &[]))
				.map(|entry| (offset, entry))
		});
		if let Some((offset, entry)) = already_verified {
			(entry, Repair { offset, corrections: Vec::new() })
		}
		else {
			if max_roots == 0 { return Err("no usable CTDB parity".into()); }
			let snapshot = Snapshot::new(geometry, &audio.pcm, &audio.quality, max_roots, killed)
				.ok_or("calculation cancelled")?;
			let Some(candidate) = find_repair(
				&snapshot,
				entries,
				&mut session.parity,
				killed,
			)?
			else { return Ok(Outcome::default()); };
			candidate
		}
	};
	let window = geometry.window(repair.offset);
	let outside = audio.quality[..window.start].iter().chain(&audio.quality[window.end..])
		.filter(|&&q| matches!(q, Quality::Weak | Quality::Erasure)).count();
	if outside != 0 {
		eprintln!("CTDB repair — {outside} uncertain stereo frames lie outside verified coverage");
	}
	let Mode::Repair { refresh, .. } = mode;
	let tracks = output::publish(toc, killed, &audio, &repair, window.clone(), entry.confidence().get(), refresh)?;
	eprintln!("CTDB repair — verified {} corrected channel words at offset {:+} frames",
		repair.corrections.len(), repair.offset);
	let coverage = track_coverage(toc, opts, &audio, window);
	session.last_repair = Some((entry.id(), repair));
	Ok(Outcome { tracks, coverage, confidence: entry.confidence().get() })
}

/// Exclude reachable, uncertain guard samples from the early-stop decision.
fn track_coverage(toc: &Toc, opts: &RipOptions, audio: &Audio, window: Range<usize>)
-> BTreeMap<u8, Coverage> {
	let Some(accessible) = super::data::accessible_range(toc, opts.offset()) else { return BTreeMap::new(); };
	let origin = i32::try_from(toc.audio_leadin_normalized()).expect("disc geometry")
		* i32::from(SAMPLES_PER_SECTOR);
	let to_disc = |at| origin + i32::try_from(at).expect("disc geometry");
	toc.audio_tracks().zip(audio.boundaries.windows(2)).filter_map(|(track, bounds)| {
		let [start, end] = [bounds[0], bounds[1]];
		let verified = start.max(window.start)..end.min(window.end);
		if verified.is_empty() { return None; }
		let mut needs_reads = false;
		let mut confirmed = u32::try_from(verified.len()).expect("disc geometry");
		let (mut likely, mut maybe, mut bad) = (0, 0, 0);
		for at in (start..verified.start).chain(verified.end..end) {
			let quality = audio.quality[at];
			needs_reads |= accessible.contains(&to_disc(at)) && matches!(quality, Quality::Weak | Quality::Erasure);
			match quality {
				Quality::Trusted => confirmed += 1,
				Quality::Likely => likely += 1,
				Quality::Weak => maybe += 1,
				Quality::Erasure => bad += 1,
			}
		}
		Some((track.number(), Coverage {
			track: to_disc(start).max(accessible.start)..to_disc(end).min(accessible.end),
			verified: to_disc(verified.start)..to_disc(verified.end),
			needs_reads,
			quality: super::TrackQuality::from_ctdb(confirmed, likely, maybe, bad),
		}))
	}).collect()
}

/// Evaluate eligible parity records and require agreement on the corrected PCM.
fn find_repair<'a>(
	snapshot: &Snapshot<'_>,
	entries: &'a [lookup::Entry],
	parity_cache: &mut BTreeMap<u64, Result<Vec<u16>, String>>,
	killed: KillSwitch,
) -> Result<Option<(&'a lookup::Entry, Repair)>, String> {
	let mut verified: Option<(&lookup::Entry, Repair)> = None;
	let mut ambiguous = false;
	for entry in entries {
		if killed.killed() { return Err("calculation cancelled".into()); }
		let label = format!("{:08x} (record {}, confidence {})", entry.disc_checksum(), entry.id(), entry.confidence().get());
		if entry.parity_url().is_none() {
			continue;
		}
		let parity = match parity_cache.entry(entry.id()).or_insert_with(|| lookup::parity(entry)) {
			Ok(data) => data,
			Err(err) => {
				eprintln!("  {label} — {err}");
				continue;
			},
		};
		let repair = match snapshot.find(entry, parity, killed) {
			Ok(repair) => repair,
			Err(Rejection::Cancelled) => return Err("calculation cancelled".into()),
			Err(reason) => {
				eprintln!("  {label} — {}", reason.description());
				ambiguous |= reason == Rejection::Ambiguous;
				continue;
			},
		};

		if repair.corrections.is_empty() { return Ok(Some((entry, repair))); }

		if let Some((_, current)) = &verified {
			ambiguous |= current.corrections != repair.corrections;
		}
		else { verified = Some((entry, repair)); }
	}

	if ambiguous { return Err("CTDB records or offsets imply different verified corrections".into()); }
	verified.map(Some).ok_or_else(|| "no CRC-verified repair at the requested confidence".into())
}

/// Encode one stereo frame in WAV byte order.
const fn pcm_frame(words: [u16; 2]) -> [u8; 4] {
	let [a, b] = words[0].to_le_bytes();
	let [c, d] = words[1].to_le_bytes();
	[a, b, c, d]
}

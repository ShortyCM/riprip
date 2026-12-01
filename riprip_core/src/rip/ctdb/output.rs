/*!
# Rip Rip Hooray: Repair Output.

Install verified PCM at the normal WAV paths and recognize it on resume.
*/

use cdtoc::{
	Toc,
	Track,
	TrackNumSet,
};
use crate::{
	KillSwitch,
	macros::log,
	track_path,
};
use std::{
	fs,
	io::{
		self,
		Read,
		Seek,
		SeekFrom,
	},
	ops::Range,
	path::Path,
};
use super::{
	Audio,
	pcm_frame,
	repair::Repair,
	Outcome,
};



/// # File Marker.
///
/// Bind a verified export to its bytes and the original disc and track.
const MARKER_MAGIC: [u8; 8] = *b"RRCTDB01";



/// Write every affected or missing WAV before replacing any normal output.
pub(super) fn publish(
	toc: &Toc,
	killed: KillSwitch,
	audio: &Audio,
	repair: &Repair,
	window: Range<usize>,
	confidence: u16,
	refresh: TrackNumSet,
) -> Option<Outcome> {
	let mut res = Outcome::new()?;

	let mut patches = repair.corrections.iter().peekable();
	for (idx, track) in toc.audio_tracks().enumerate() {
		if killed.killed() || audio.boundaries.len() <= idx { return None; }

		let start = audio.boundaries[idx];
		let end = audio.boundaries[idx + 1];
		let changed =
			patches.peek().is_some_and(|&&(at, _)| at < end * 2) ||
			audio.overlap_changes.get(audio.overlap_changes.partition_point(|&at| at < start))
				.is_some_and(|&at| at < end) || refresh.contains(track.number());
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
		let crc = wave_crc(&src).ok()?;
		let staged_marker = src.with_extension("info");
		let mut marker = Vec::from(MARKER_MAGIC);
		marker.extend(track_id(toc, track).to_le_bytes());
		marker.extend(crc.to_le_bytes());
		marker.extend(confidence.to_le_bytes());
		if let Err(e) = fs::write(&staged_marker, marker) {
			log!(@warn "CTDB Repair: unable to stage repair metadata ({e})");
			return None;
		}
		res.insert_repair(track);
	}

	if res.is_empty() {
		log!(@trace "No tracks needed to be repaired.");
		None
	}
	else { Some(res) }
}

/// Confirm a retained WAV contains the verified slice before skipping its reads.
fn matches_wave(path: &Path, frames: usize, start: usize, pcm: &[u16]) -> io::Result<bool> {
	use crate::rip::data::WAVE_HEADER;
	let mut wav = fs::File::open(path)?;
	let mut header = [0; WAVE_HEADER.len()];
	wav.read_exact(&mut header)?;
	let data_len = u32::try_from(frames * 4).map_err(io::Error::other)?;
	if header[..4] != WAVE_HEADER[..4] || header[8..40] != WAVE_HEADER[8..40] ||
		header[40..] != data_len.to_le_bytes() ||
		wav.metadata()?.len() != u64::from(data_len) + header.len() as u64
	{
		return Ok(false);
	}
	wav.seek(SeekFrom::Current(i64::try_from(start * 4).map_err(io::Error::other)?))?;
	let mut bytes = [0; 16_384];
	for block in pcm.chunks(bytes.len() / 2) {
		let bytes = &mut bytes[..block.len() * 2];
		wav.read_exact(bytes)?;
		if !bytes.as_chunks::<2>().0.iter().zip(block).all(|(&got, &word)| got == word.to_le_bytes()) {
			return Ok(false);
		}
	}
	Ok(true)
}

/// Fingerprint one complete WAV, including the audio header.
fn wave_crc(path: &Path) -> io::Result<u32> {
	let mut wav = fs::File::open(path)?;
	let mut crc = crc32fast::Hasher::new();
	let mut buffer = [0; 16_384];
	loop {
		let len = wav.read(&mut buffer)?;
		if len == 0 { return Ok(crc.finalize()); }
		crc.update(&buffer[..len]);
	}
}

/// Disambiguate discs that share a cache name.
fn track_id(toc: &Toc, track: Track) -> u32 {
	let mut crc = crc32fast::Hasher::new();
	crc.update(toc.to_string().as_bytes());
	crc.update(&[track.number()]);
	crc.finalize()
}

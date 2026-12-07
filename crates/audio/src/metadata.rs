//! Recording start time from file metadata: BWF `bext`/iXML in WAV, ID3v2 in MP3, and
//! `©day`/`mvhd` in MP4/M4A. Everything here is best effort and never fails loudly.

use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Largest metadata chunk we are willing to read into memory.
const MAX_META_CHUNK: u64 = 1 << 20;

/// A RIFF/RF64 chunk header: id, payload offset, payload size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiffChunk {
    /// Four-character chunk id, e.g. `"bext"`.
    pub id: String,
    /// Absolute offset of the chunk payload.
    pub offset: u64,
    /// Payload size in bytes.
    pub size: u64,
}

/// List the top-level chunks of a RIFF/RF64/BW64 WAVE file (diagnostics and metadata lookup).
pub fn wav_chunks(path: &Path) -> std::io::Result<Vec<RiffChunk>> {
    let mut f = BufReader::new(File::open(path)?);
    read_wav_chunks(&mut f)
}

fn read_wav_chunks<R: Read + Seek>(f: &mut R) -> std::io::Result<Vec<RiffChunk>> {
    let invalid = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a RIFF WAVE file");
    let file_len = f.seek(SeekFrom::End(0))?;
    f.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; 12];
    f.read_exact(&mut hdr)?;
    let riff = &hdr[0..4];
    if !(riff == b"RIFF" || riff == b"RF64" || riff == b"BW64") || &hdr[8..12] != b"WAVE" {
        return Err(invalid());
    }
    let rf64 = riff != b"RIFF";
    let mut ds64_data_size: Option<u64> = None;
    let mut chunks = Vec::new();
    let mut pos = 12u64;
    while pos + 8 <= file_len && chunks.len() < 1024 {
        f.seek(SeekFrom::Start(pos))?;
        let mut ch = [0u8; 8];
        if f.read_exact(&mut ch).is_err() {
            break;
        }
        let id = String::from_utf8_lossy(&ch[0..4]).into_owned();
        let mut size = u64::from(u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]));
        if rf64 && &ch[0..4] == b"ds64" && size >= 16 {
            let mut d = [0u8; 16];
            f.read_exact(&mut d)?;
            ds64_data_size = Some(u64::from_le_bytes(d[8..16].try_into().unwrap_or_default()));
        }
        if &ch[0..4] == b"data" && size == u64::from(u32::MAX) {
            size = ds64_data_size.unwrap_or(file_len.saturating_sub(pos + 8));
        }
        let offset = pos + 8;
        // Clamp a size that runs past the end (truncated recording).
        let size_clamped = size.min(file_len.saturating_sub(offset));
        chunks.push(RiffChunk { id, offset, size: size_clamped });
        pos = offset.saturating_add(size).saturating_add(size & 1);
    }
    Ok(chunks)
}

fn read_chunk<R: Read + Seek>(f: &mut R, c: &RiffChunk) -> Option<Vec<u8>> {
    if c.size > MAX_META_CHUNK {
        return None;
    }
    f.seek(SeekFrom::Start(c.offset)).ok()?;
    let mut buf = vec![0u8; c.size as usize];
    f.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// Parse "yyyy-mm-dd" with any single-character separators (`-`, `:`, `/`, `.`, space).
fn parse_date(s: &str) -> Option<NaiveDate> {
    let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let b = s.as_bytes();
    if b.len() < 10 {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<u32>().ok();
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    NaiveDate::from_ymd_opt(i32::try_from(y).ok()?, m, d)
}

/// Parse "hh:mm:ss" with any single-character separators (`:`, `-`, `.`, space).
fn parse_time(s: &str) -> Option<NaiveTime> {
    let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    if s.len() < 8 {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<u32>().ok();
    NaiveTime::from_hms_opt(num(0..2)?, num(3..5)?, num(6..8)?)
}

/// A plausible recording date (rejects zeroed or wildly wrong clocks).
fn plausible(dt: NaiveDateTime) -> Option<NaiveDateTime> {
    use chrono::Datelike;
    (1980..=2200).contains(&dt.year()).then_some(dt)
}

/// BWF `bext`: OriginationDate (10 bytes at 320) and OriginationTime (8 bytes at 330).
pub(crate) fn bext_time(bext: &[u8]) -> Option<NaiveDateTime> {
    let date = std::str::from_utf8(bext.get(320..330)?).ok()?;
    let time = std::str::from_utf8(bext.get(330..338)?).ok()?;
    plausible(NaiveDateTime::new(parse_date(date)?, parse_time(time)?))
}

/// Text content of the first `<tag>…</tag>` in `xml`.
fn xml_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let len = xml[start..].find(&close)?;
    Some(xml[start..start + len].trim())
}

/// iXML: `<BEXT><BWF_ORIGINATION_DATE>` and `<BWF_ORIGINATION_TIME>`.
pub(crate) fn ixml_time(ixml: &[u8]) -> Option<NaiveDateTime> {
    let xml = String::from_utf8_lossy(ixml);
    let date = parse_date(xml_tag(&xml, "BWF_ORIGINATION_DATE")?)?;
    let time = parse_time(xml_tag(&xml, "BWF_ORIGINATION_TIME")?)?;
    plausible(NaiveDateTime::new(date, time))
}

fn wav_time(path: &Path) -> Option<NaiveDateTime> {
    let mut f = BufReader::new(File::open(path).ok()?);
    let chunks = read_wav_chunks(&mut f).ok()?;
    let find = |id: &str| chunks.iter().find(|c| c.id == id);
    if let Some(t) = find("bext").and_then(|c| read_chunk(&mut f, c)).and_then(|b| bext_time(&b)) {
        return Some(t);
    }
    find("iXML").and_then(|c| read_chunk(&mut f, c)).and_then(|b| ixml_time(&b))
}

fn id3_to_naive(ts: id3::Timestamp) -> Option<NaiveDateTime> {
    let date = NaiveDate::from_ymd_opt(ts.year, u32::from(ts.month?), u32::from(ts.day?))?;
    let time = NaiveTime::from_hms_opt(
        u32::from(ts.hour?),
        u32::from(ts.minute?),
        u32::from(ts.second.unwrap_or(0)),
    )?;
    plausible(NaiveDateTime::new(date, time))
}

fn mp3_time(path: &Path) -> Option<NaiveDateTime> {
    use id3::TagLike;
    let tag = id3::Tag::read_from_path(path).ok()?;
    tag.date_recorded()
        .and_then(id3_to_naive)
        .or_else(|| tag.date_released().and_then(id3_to_naive))
}

/// Seconds since 1904-01-01 UTC (QuickTime epoch) as local wall-clock time.
fn mac_epoch_to_local(secs: u64) -> Option<NaiveDateTime> {
    const MAC_TO_UNIX: i64 = 2_082_844_800;
    if secs == 0 {
        return None;
    }
    let unix = i64::try_from(secs).ok()? - MAC_TO_UNIX;
    let utc = Utc.timestamp_opt(unix, 0).single()?;
    plausible(utc.with_timezone(&Local).naive_local())
}

/// Parse an ISO-8601-ish `©day` value. With an offset or `Z` it is converted to local time;
/// without one it is taken as local wall-clock time. Date-only values are rejected.
fn parse_day(s: &str) -> Option<NaiveDateTime> {
    let s = s.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return plausible(dt.with_timezone(&Local).naive_local());
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S%z"] {
        if let Ok(dt) = DateTime::parse_from_str(s, fmt) {
            return plausible(dt.with_timezone(&Local).naive_local());
        }
    }
    for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M"] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(s, fmt) {
            return plausible(dt);
        }
    }
    None
}

/// Iterate MP4 boxes in `buf`: yields (type, payload).
fn mp4_boxes(buf: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut pos = 0usize;
    std::iter::from_fn(move || {
        if pos + 8 > buf.len() {
            return None;
        }
        let size32 = u32::from_be_bytes(buf[pos..pos + 4].try_into().ok()?) as usize;
        let kind = &buf[pos + 4..pos + 8];
        let (hdr, size) = match size32 {
            0 => (8, buf.len() - pos),
            1 => {
                let s = u64::from_be_bytes(buf.get(pos + 8..pos + 16)?.try_into().ok()?);
                (16, usize::try_from(s).ok()?)
            }
            s => (8, s),
        };
        if size < hdr || pos + size > buf.len() {
            return None;
        }
        let payload = &buf[pos + hdr..pos + size];
        pos += size;
        Some((kind, payload))
    })
}

fn find_box<'a>(buf: &'a [u8], kind: &[u8]) -> Option<&'a [u8]> {
    mp4_boxes(buf).find(|(k, _)| *k == kind).map(|(_, p)| p)
}

/// Read the top-level `moov` box of an MP4 file into memory (bounded).
fn read_moov(path: &Path) -> Option<Vec<u8>> {
    let mut f = BufReader::new(File::open(path).ok()?);
    let len = f.seek(SeekFrom::End(0)).ok()?;
    let mut pos = 0u64;
    while pos + 8 <= len {
        f.seek(SeekFrom::Start(pos)).ok()?;
        let mut h = [0u8; 8];
        f.read_exact(&mut h).ok()?;
        let mut size = u64::from(u32::from_be_bytes(h[0..4].try_into().ok()?));
        let mut hdr = 8u64;
        if size == 1 {
            let mut e = [0u8; 8];
            f.read_exact(&mut e).ok()?;
            size = u64::from_be_bytes(e);
            hdr = 16;
        } else if size == 0 {
            size = len - pos;
        }
        if size < hdr {
            return None;
        }
        if &h[4..8] == b"moov" {
            let body = size - hdr;
            if body > 64 * MAX_META_CHUNK {
                return None;
            }
            let mut buf = vec![0u8; body as usize];
            f.read_exact(&mut buf).ok()?;
            return Some(buf);
        }
        pos += size;
    }
    None
}

fn mp4_time(path: &Path) -> Option<NaiveDateTime> {
    let moov = read_moov(path)?;
    // ©day in moov/udta/meta/ilst (meta is a full box: skip 4 bytes of version/flags).
    let day = find_box(&moov, b"udta")
        .and_then(|udta| find_box(udta, b"meta"))
        .and_then(|meta| find_box(meta.get(4..)?, b"ilst"))
        .and_then(|ilst| find_box(ilst, b"\xa9day"))
        .and_then(|day| find_box(day, b"data"))
        .and_then(|data| std::str::from_utf8(data.get(8..)?).ok())
        .and_then(parse_day);
    if day.is_some() {
        return day;
    }
    let mvhd = find_box(&moov, b"mvhd")?;
    let created = match mvhd.first()? {
        1 => u64::from_be_bytes(mvhd.get(4..12)?.try_into().ok()?),
        _ => u64::from(u32::from_be_bytes(mvhd.get(4..8)?.try_into().ok()?)),
    };
    mac_epoch_to_local(created)
}

/// Recording start time from the file's own metadata, dispatching on content, not extension.
pub(crate) fn recording_time(path: &Path) -> Option<NaiveDateTime> {
    let mut magic = [0u8; 12];
    {
        let mut f = File::open(path).ok()?;
        let n = f.read(&mut magic).ok()?;
        if n < 12 {
            return None;
        }
    }
    match &magic {
        m if (&m[0..4] == b"RIFF" || &m[0..4] == b"RF64" || &m[0..4] == b"BW64")
            && &m[8..12] == b"WAVE" =>
        {
            wav_time(path)
        }
        m if &m[4..8] == b"ftyp" => mp4_time(path),
        m if &m[0..3] == b"ID3" => mp3_time(path),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_times_with_various_separators() {
        let d = NaiveDate::from_ymd_opt(2026, 12, 7).unwrap();
        assert_eq!(parse_date("2026-12-07"), Some(d));
        assert_eq!(parse_date("2026:12:07"), Some(d));
        assert_eq!(parse_date("2026/12/07\0"), Some(d));
        assert_eq!(parse_date("0000-00-00"), None);
        let t = NaiveTime::from_hms_opt(12, 59, 8).unwrap();
        assert_eq!(parse_time("12:59:08"), Some(t));
        assert_eq!(parse_time("12-59-08"), Some(t));
        assert_eq!(parse_time("12.59.08"), Some(t));
        assert_eq!(parse_time("\0\0\0\0\0\0\0\0"), None);
    }

    #[test]
    fn bext_layout() {
        let mut bext = vec![0u8; 602];
        bext[320..330].copy_from_slice(b"2026-12-07");
        bext[330..338].copy_from_slice(b"11:36:53");
        let want = NaiveDate::from_ymd_opt(2026, 12, 7).unwrap().and_hms_opt(11, 36, 53).unwrap();
        assert_eq!(bext_time(&bext), Some(want));
        assert_eq!(bext_time(&bext[..100]), None);
    }

    #[test]
    fn ixml_fallback() {
        let xml = b"<BWFXML><BEXT><BWF_ORIGINATION_DATE>2024-01-02</BWF_ORIGINATION_DATE>\
            <BWF_ORIGINATION_TIME>03:04:05</BWF_ORIGINATION_TIME></BEXT></BWFXML>";
        let want = NaiveDate::from_ymd_opt(2024, 1, 2).unwrap().and_hms_opt(3, 4, 5).unwrap();
        assert_eq!(ixml_time(xml), Some(want));
        assert_eq!(ixml_time(b"<BWFXML><TAKE>3</TAKE></BWFXML>"), None);
    }

    #[test]
    fn day_strings() {
        let naive = NaiveDate::from_ymd_opt(2024, 5, 1).unwrap().and_hms_opt(10, 0, 0).unwrap();
        assert_eq!(parse_day("2024-05-01T10:00:00"), Some(naive));
        assert!(parse_day("2024-05-01T10:00:00Z").is_some());
        assert_eq!(parse_day("2024"), None);
    }
}

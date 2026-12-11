//! Loading NASA SMAP/MSL telemetry (.npy, float64, column 0 is the telemetry value) and the expert labels.
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Reads column 0 of a 2-D little-endian float64 .npy file, using only the standard library.
pub fn read_npy_col0(path: &Path) -> Result<Vec<f64>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not a .npy file", path.display()));
    }
    let (hlen, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[start..start + hlen]).map_err(|e| e.to_string())?;
    if !header.contains("'<f8'") || header.contains("'fortran_order': True") {
        return Err(format!("{}: expected C-order float64, header {header}", path.display()));
    }
    let shape = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or("no shape")?;
    let dims: Vec<usize> = shape.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let (rows, cols) = match dims.as_slice() {
        [r] => (*r, 1),
        [r, c] => (*r, *c),
        _ => return Err(format!("unsupported shape {shape}")),
    };
    let body = &bytes[start + hlen..];
    (0..rows)
        .map(|r| {
            let o = r * cols * 8;
            body.get(o..o + 8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).ok_or("truncated".to_string())
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Channel {
    pub id: String,
    pub spacecraft: String,
    pub anomalies: Vec<(usize, usize)>, // inclusive index ranges labeled by NASA engineers
}

/// Parses labeled_anomalies.csv (quoted fields contain commas, so a small quote-aware splitter is used).
pub fn read_labels(path: &Path) -> Result<Vec<Channel>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut seen = HashMap::new();
    let mut out = Vec::new();
    for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let mut fields = Vec::new();
        let (mut cur, mut quoted) = (String::new(), false);
        for ch in line.chars() {
            match ch {
                '"' => quoted = !quoted,
                ',' if !quoted => fields.push(std::mem::take(&mut cur)),
                _ => cur.push(ch),
            }
        }
        fields.push(cur);
        if fields.len() < 3 || seen.insert(fields[0].clone(), ()).is_some() {
            continue; // the file lists P-2 twice; keep the first, as the original paper's code does
        }
        let nums: Vec<usize> = fields[2]
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|s| s.parse().ok())
            .collect();
        let anomalies = nums.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0], c[1])).collect();
        out.push(Channel { id: fields[0].clone(), spacecraft: fields[1].clone(), anomalies });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_quoted_label_rows() {
        let dir = std::env::temp_dir().join("telemon_labels_test");
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("l.csv");
        fs::write(&p, "chan_id,spacecraft,anomaly_sequences,class,num_values\n\
                       P-1,SMAP,\"[[2149, 2349], [4536, 4844]]\",\"[contextual, contextual]\",8505\n\
                       P-1,SMAP,\"[[1, 2]]\",[point],10\n").unwrap();
        let ch = read_labels(&p).unwrap();
        assert_eq!(ch.len(), 1);
        assert_eq!(ch[0].anomalies, vec![(2149, 2349), (4536, 4844)]);
    }

    #[test]
    fn reads_npy_first_column() {
        let mut header = "{'descr': '<f8', 'fortran_order': False, 'shape': (3, 2), }".to_string();
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend((header.len() as u16).to_le_bytes());
        b.extend(header.as_bytes());
        for v in [1.0f64, 9.0, 2.0, 9.0, 3.0, 9.0] {
            b.extend(v.to_le_bytes());
        }
        let p = std::env::temp_dir().join("telemon_test.npy");
        fs::write(&p, b).unwrap();
        assert_eq!(read_npy_col0(&p).unwrap(), vec![1.0, 2.0, 3.0]);
    }
}

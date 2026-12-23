//! Experimental word-level lip reading (PC only).
//!
//! Model: Auto-AVSR visual speech recognition (Ma et al., 2023), exported to ONNX by
//! `tools/export_lipreader.py`. The page sends mouth crops (88x88 grayscale, 25 fps);
//! this module runs the encoder once, then a joint attention + CTC beam search.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use serde::Serialize;
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::DialogExt;

const SIZE: usize = 88;
const MEAN: f32 = 0.421;
const STD: f32 = 0.165;
const BEAM: usize = 8;
const CTC_WEIGHT: f32 = 0.1;
const MAX_FRAMES: usize = 25 * 20; // 20 s per segment

struct Model {
    _env: ort::environment::Environment,
    encoder: Session,
    decoder: Session,
    tokens: Vec<String>,
}

static MODEL: Mutex<Option<Model>> = Mutex::new(None);

#[derive(Serialize)]
pub struct Status {
    installed: bool,
    folder: String,
}

fn model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let d = app
        .path()
        .app_data_dir()
        .map_err(|e| e.to_string())?
        .join("lipreader");
    Ok(d)
}

fn installed(dir: &Path) -> bool {
    ["encoder.onnx", "decoder.onnx", "tokens.txt"]
        .iter()
        .all(|f| dir.join(f).exists())
}

#[tauri::command]
pub fn lip_status(app: AppHandle) -> Result<Status, String> {
    let dir = model_dir(&app)?;
    Ok(Status {
        installed: installed(&dir),
        folder: dir.display().to_string(),
    })
}

/// Ask for lipreader-model.zip and unpack it into the app's data folder.
#[tauri::command]
pub async fn lip_install(app: AppHandle) -> Result<Status, String> {
    let picked = app
        .dialog()
        .file()
        .add_filter("Lip reading model", &["zip"])
        .blocking_pick_file();
    let Some(picked) = picked else {
        return Err("cancelled".into());
    };
    let src = picked.into_path().map_err(|e| e.to_string())?;
    let dir = model_dir(&app)?;
    tauri::async_runtime::spawn_blocking(move || unpack(&src, &dir))
        .await
        .map_err(|e| e.to_string())??;
    *MODEL.lock().unwrap() = None;
    lip_status(app)
}

fn unpack(zip_path: &Path, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let f = fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| format!("not a model zip: {e}"))?;
    let mut found = 0;
    for i in 0..z.len() {
        let mut entry = z.by_index(i).map_err(|e| e.to_string())?;
        let name = Path::new(entry.name())
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if ["encoder.onnx", "decoder.onnx", "tokens.txt", "LICENSE.txt"].contains(&name.as_str()) {
            let mut out = fs::File::create(dir.join(&name)).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            if name != "LICENSE.txt" {
                found += 1;
            }
        }
    }
    if found < 3 {
        return Err("The zip does not contain encoder.onnx, decoder.onnx and tokens.txt".into());
    }
    Ok(())
}

fn load(dir: &Path) -> Result<Model, String> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let env = ort::init().build().map_err(|e| e.to_string())?;
    let mk = |p: PathBuf| -> Result<Session, String> {
        let mut b = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads)
            .map_err(|e| e.to_string())?;
        b.commit_from_file(p).map_err(|e| e.to_string())
    };
    let mut tokens = String::new();
    fs::File::open(dir.join("tokens.txt"))
        .and_then(|mut f| f.read_to_string(&mut tokens))
        .map_err(|e| e.to_string())?;
    let encoder = mk(dir.join("encoder.onnx"))?;
    let decoder = mk(dir.join("decoder.onnx"))?;
    Ok(Model {
        _env: env,
        encoder,
        decoder,
        tokens: tokens.lines().map(|s| s.to_string()).collect(),
    })
}

#[derive(Serialize)]
pub struct LipText {
    text: String,
    /// Average per-token log probability; closer to 0 means the model was surer.
    score: f32,
    frames: usize,
}

/// Body: 4-byte little-endian frame count, then frames x 88 x 88 grayscale bytes at 25 fps.
#[tauri::command]
pub async fn lip_read(app: AppHandle, request: tauri::ipc::Request<'_>) -> Result<LipText, String> {
    let body = match request.body() {
        tauri::ipc::InvokeBody::Raw(b) => b.clone(),
        _ => return Err("expected raw bytes".into()),
    };
    let dir = model_dir(&app)?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = MODEL.lock().unwrap();
        if guard.is_none() {
            if !installed(&dir) {
                return Err("The lip reading model is not installed.".to_string());
            }
            *guard = Some(load(&dir)?);
        }
        recognise(guard.as_mut().unwrap(), &body)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn recognise(m: &mut Model, body: &[u8]) -> Result<LipText, String> {
    if body.len() < 4 {
        return Err("empty".into());
    }
    let t = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
    let px = &body[4..];
    if t == 0 || px.len() != t * SIZE * SIZE {
        return Err(format!("bad frame data ({} frames, {} bytes)", t, px.len()));
    }
    if t > MAX_FRAMES {
        return Err("segment too long".into());
    }
    let video: Vec<f32> = px.iter().map(|&v| (v as f32 / 255.0 - MEAN) / STD).collect();
    let input = Tensor::from_array(([1usize, t, 1, SIZE, SIZE], video)).map_err(|e| e.to_string())?;
    let out = m
        .encoder
        .run(ort::inputs!["video" => input])
        .map_err(|e| e.to_string())?;
    let (eshape, enc) = out["enc"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    let (cshape, ctc) = out["ctc_logp"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
    let te = eshape[1] as usize;
    let dim = eshape[2] as usize;
    let vocab = cshape[2] as usize;
    let enc = enc.to_vec();
    let ctc = ctc.to_vec();
    drop(out);
    let (ids, score) = beam_search(m, &enc, te, dim, &ctc, vocab)?;
    let mut text = String::new();
    for id in ids {
        if let Some(tok) = m.tokens.get(id) {
            if tok.starts_with('<') {
                continue;
            }
            text.push_str(tok);
        }
    }
    let text = text.replace('\u{2581}', " ").trim().to_string();
    Ok(LipText { text, score, frames: t })
}

#[derive(Clone)]
struct Hyp {
    ys: Vec<i64>,
    score: f32,
    att: f32,
    ctc_psi: f32,
    r_n: Vec<f32>,
    r_b: Vec<f32>,
}

fn lse(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// CTC prefix score of extending `h` with token `c` (Watanabe et al. 2017).
fn ctc_extend(h: &Hyp, c: usize, x: &[f32], t: usize, v: usize, eos: usize) -> (f32, Vec<f32>, Vec<f32>) {
    let ninf = f32::NEG_INFINITY;
    if c == eos {
        return (lse(h.r_n[t - 1], h.r_b[t - 1]), vec![], vec![]);
    }
    let last = if h.ys.len() > 1 { Some(*h.ys.last().unwrap() as usize) } else { None };
    let mut rn = vec![ninf; t];
    let mut rb = vec![ninf; t];
    if last.is_none() {
        rn[0] = x[c];
    }
    let phi = |i: usize| -> f32 {
        if Some(c) == last {
            h.r_b[i]
        } else {
            lse(h.r_n[i], h.r_b[i])
        }
    };
    let mut psi = rn[0];
    for i in 1..t {
        let p = phi(i - 1);
        rn[i] = lse(rn[i - 1], p) + x[i * v + c];
        rb[i] = lse(rn[i - 1], rb[i - 1]) + x[i * v];
        psi = lse(psi, p + x[i * v + c]);
    }
    (psi, rn, rb)
}

fn beam_search(m: &mut Model, enc: &[f32], te: usize, dim: usize, ctc: &[f32], v: usize) -> Result<(Vec<usize>, f32), String> {
    let eos = v - 1;
    let ninf = f32::NEG_INFINITY;
    // Empty prefix: only blanks so far.
    let mut rb0 = vec![ninf; te];
    let mut acc = 0.0;
    for i in 0..te {
        acc += ctc[i * v];
        rb0[i] = acc;
    }
    let mut beams = vec![Hyp { ys: vec![eos as i64], score: 0.0, att: 0.0, ctc_psi: 0.0, r_n: vec![ninf; te], r_b: rb0 }];
    let mut ended: Vec<Hyp> = vec![];
    let maxlen = te.max(4);
    for _step in 0..maxlen {
        let b = beams.len();
        let l = beams[0].ys.len();
        let mut toks = Vec::with_capacity(b * l);
        for h in &beams {
            toks.extend_from_slice(&h.ys);
        }
        let mut mem = Vec::with_capacity(b * te * dim);
        for _ in 0..b {
            mem.extend_from_slice(enc);
        }
        let tt = Tensor::from_array(([b, l], toks)).map_err(|e| e.to_string())?;
        let mt = Tensor::from_array(([b, te, dim], mem)).map_err(|e| e.to_string())?;
        let out = m
            .decoder
            .run(ort::inputs!["tokens" => tt, "enc" => mt])
            .map_err(|e| e.to_string())?;
        let (_s, logp) = out["logp"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let logp = logp.to_vec();
        drop(out);
        let mut cands: Vec<Hyp> = vec![];
        let pre = (BEAM as f32 * 1.5) as usize;
        for (bi, h) in beams.iter().enumerate() {
            let row = &logp[bi * v..(bi + 1) * v];
            let mut idx: Vec<usize> = (1..v).collect();
            idx.sort_unstable_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap());
            idx.truncate(pre);
            for c in idx {
                let (psi, rn, rb) = ctc_extend(h, c, ctc, te, v, eos);
                if psi == ninf {
                    continue;
                }
                let att = h.att + row[c];
                let score = h.score + (1.0 - CTC_WEIGHT) * row[c] + CTC_WEIGHT * (psi - h.ctc_psi);
                let mut ys = h.ys.clone();
                ys.push(c as i64);
                cands.push(Hyp { ys, score, att, ctc_psi: psi, r_n: rn, r_b: rb });
            }
        }
        cands.sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        cands.truncate(BEAM);
        beams = vec![];
        for h in cands {
            if *h.ys.last().unwrap() as usize == eos {
                ended.push(h);
            } else {
                beams.push(h);
            }
        }
        let best_end = ended.iter().map(|h| h.score).fold(ninf, f32::max);
        let best_run = beams.iter().map(|h| h.score).fold(ninf, f32::max);
        // Scores only fall as hypotheses grow, so nothing running can beat the best ended one.
        if beams.is_empty() || best_run < best_end {
            break;
        }
    }
    if ended.is_empty() {
        ended = beams;
    }
    let best = ended
        .into_iter()
        .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap())
        .ok_or("no result")?;
    let n = best.ys.len().saturating_sub(1).max(1) as f32;
    let ids: Vec<usize> = best.ys[1..].iter().map(|&x| x as usize).filter(|&x| x != eos).collect();
    Ok((ids, best.att / n))
}

//! Decision gateway in front of vLLM.
//! One customer request = one message + up to N questions, each against a fixed options menu. Per question the
//! prompt is [system + options menu] (block-aligned, cached by vLLM) + [question text + message + answer tail]
//! (computed per request). The gateway tokenizes the message once and each question text once, and sends all of a
//! request's prompts as ONE batched /v1/completions call to ONE engine. Engines are chosen by the set of menus
//! (cache affinity) with spill-over to the least-loaded engine. Replies carry calibrated probabilities over each
//! question's own options.
use axum::{extract::State, http::StatusCode, routing::{get, post}, Json, Router};
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "0.0.0.0:9000")]
    listen: String,
    /// vLLM servers, comma separated (one per engine)
    #[arg(long, value_delimiter = ',', default_value = "http://127.0.0.1:8001")]
    backends: Vec<String>,
    #[arg(long, default_value = "/home/ubuntu/gateway/gateway_config.json")]
    config: String,
    #[arg(long, default_value = "/home/ubuntu/merged/tokenizer.json")]
    tokenizer: String,
    /// stay on the cache-affinity engine unless it has this many more questions in flight than the least-loaded one
    #[arg(long, default_value_t = 40)]
    spill_slack: usize,
    /// check tokenization against Python's ids (jsonl of {"message", "ids"}) and exit
    #[arg(long)]
    selftest: Option<String>,
}

#[derive(Deserialize)]
struct MenuCfg { id: String, #[serde(rename = "type")] qtype: String, n_options: usize, prefix_ids: Vec<u32> }
#[derive(Deserialize)]
struct Cfg { model: String, tail_text: String, question_format: String, letter_ids: Vec<u32>,
             temperature_by_type: HashMap<String, f64>, menus: Vec<MenuCfg> }

struct Menu { n: usize, temp: f64, prefix_json: String }
struct Backend { url: String, inflight: AtomicUsize }
struct App {
    tok: tokenizers::Tokenizer,
    tail: String,
    question_format: String,
    menus: Vec<Menu>,
    by_id: HashMap<String, usize>,
    letter_keys: Vec<String>,
    body_head: String,
    body_tail: String,
    backends: Vec<Backend>,
    client: reqwest::Client,
    slack: usize,
}

struct Inflight<'a> { b: &'a Backend, n: usize }
impl Drop for Inflight<'_> { fn drop(&mut self) { self.b.inflight.fetch_sub(self.n, Relaxed); } }

#[derive(Deserialize)]
struct QReq { menu: String, text: String }
#[derive(Deserialize)]
struct DecideReq { message: String, questions: Vec<QReq> }
#[derive(Serialize)]
struct Answer { menu: String, answer: String, probs: Vec<f64> }
#[derive(Serialize)]
struct DecideResp { answers: Vec<Answer>, engine: usize }

#[derive(Deserialize)]
struct VResp { choices: Vec<VChoice> }
#[derive(Deserialize)]
struct VChoice { index: usize, logprobs: Option<VLp> }
#[derive(Deserialize)]
struct VLp { top_logprobs: Vec<Option<HashMap<String, f64>>> }

type Err = (StatusCode, String);
fn bad(code: StatusCode, m: impl ToString) -> Err { (code, m.to_string()) }

impl App {
    fn pick(&self, key: u64) -> usize {
        let n = self.backends.len();
        if n == 1 { return 0; }
        let home = (key % n as u64) as usize;
        let loads: Vec<usize> = self.backends.iter().map(|b| b.inflight.load(Relaxed)).collect();
        let (min_i, min_l) = loads.iter().copied().enumerate().min_by_key(|&(_, l)| l).unwrap();
        if loads[home] <= min_l + self.slack { home } else { min_i }
    }

    fn encode_csv(&self, text: &str) -> Result<String, Err> {
        let enc = self.tok.encode(text, false).map_err(|e| bad(StatusCode::BAD_REQUEST, e))?;
        let mut csv = String::with_capacity(enc.get_ids().len() * 7);
        for (i, id) in enc.get_ids().iter().enumerate() {
            if i > 0 { csv.push(','); }
            let _ = write!(csv, "{id}");
        }
        Ok(csv)
    }

    /// one prompt per question: cached menu prefix ids, then question ids, then message + tail ids
    fn body(&self, menus: &[usize], texts: &[&str], message: &str) -> Result<String, Err> {
        let msg = self.encode_csv(&format!("{message}{}", self.tail))?;
        let mut body = String::with_capacity(self.body_head.len() + self.body_tail.len()
            + menus.iter().map(|&m| self.menus[m].prefix_json.len() + msg.len() + 256).sum::<usize>());
        body.push_str(&self.body_head);
        for (j, (&m, t)) in menus.iter().zip(texts).enumerate() {
            if j > 0 { body.push(','); }
            body.push_str(&self.menus[m].prefix_json);
            body.push_str(&self.encode_csv(&self.question_format.replace("{text}", t))?);
            body.push(',');
            body.push_str(&msg);
            body.push(']');
        }
        body.push_str(&self.body_tail);
        Ok(body)
    }

    async fn decide(&self, req: DecideReq) -> Result<DecideResp, Err> {
        let qidx: Vec<usize> = req.questions.iter().map(|q| self.by_id.get(&q.menu).copied()
            .ok_or_else(|| bad(StatusCode::BAD_REQUEST, format!("unknown menu {}", q.menu)))).collect::<Result<_, _>>()?;
        if qidx.is_empty() { return Err(bad(StatusCode::BAD_REQUEST, "no questions")); }
        let texts: Vec<&str> = req.questions.iter().map(|q| q.text.as_str()).collect();
        let body = self.body(&qidx, &texts, &req.message)?;

        let mut h = std::collections::hash_map::DefaultHasher::new();
        qidx.hash(&mut h);
        let e = self.pick(h.finish());
        let backend = &self.backends[e];
        backend.inflight.fetch_add(qidx.len(), Relaxed);
        let _guard = Inflight { b: backend, n: qidx.len() };
        let resp = self.client.post(&backend.url).header("content-type", "application/json").body(body)
            .send().await.map_err(|e| bad(StatusCode::BAD_GATEWAY, e))?;
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| bad(StatusCode::BAD_GATEWAY, e))?;
        if !status.is_success() {
            return Err(bad(StatusCode::BAD_GATEWAY, format!("engine {e}: {status}: {}", String::from_utf8_lossy(&bytes))));
        }
        let v: VResp = serde_json::from_slice(&bytes).map_err(|e| bad(StatusCode::BAD_GATEWAY, e))?;

        let mut answers: Vec<Option<Answer>> = (0..qidx.len()).map(|_| None).collect();
        for c in v.choices {
            let mi = *qidx.get(c.index).ok_or_else(|| bad(StatusCode::BAD_GATEWAY, "bad choice index"))?;
            let q = &self.menus[mi];
            let top = c.logprobs.and_then(|l| l.top_logprobs.into_iter().next().flatten())
                .ok_or_else(|| bad(StatusCode::BAD_GATEWAY, "no logprobs"))?;
            let mut z = Vec::with_capacity(q.n);
            for key in &self.letter_keys[..q.n] {
                let lp = top.get(key).ok_or_else(|| bad(StatusCode::BAD_GATEWAY, format!("missing {key}")))?;
                z.push(lp / q.temp);
            }
            let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = z.iter().map(|x| (x - m).exp()).sum();
            let probs: Vec<f64> = z.iter().map(|x| (x - m).exp() / s).collect();
            let best = probs.iter().cloned().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
            answers[c.index] = Some(Answer { menu: req.questions[c.index].menu.clone(), answer: ((b'A' + best as u8) as char).to_string(), probs });
        }
        let answers = answers.into_iter().collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad(StatusCode::BAD_GATEWAY, "missing answers"))?;
        Ok(DecideResp { answers, engine: e })
    }
}

async fn decide(State(app): State<Arc<App>>, Json(req): Json<DecideReq>) -> Result<Json<DecideResp>, Err> {
    app.decide(req).await.map(Json)
}

async fn health(State(app): State<Arc<App>>) -> String {
    app.backends.iter().enumerate().map(|(i, b)| format!("engine {i} {} inflight {}\n", b.url, b.inflight.load(Relaxed))).collect()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let cfg: Cfg = serde_json::from_reader(std::fs::File::open(&args.config)?)?;
    let tok = tokenizers::Tokenizer::from_file(&args.tokenizer).map_err(|e| anyhow::anyhow!(e))?;

    if let Some(path) = args.selftest {
        let (mut n, mut bad_n) = (0, 0);
        for line in std::fs::read_to_string(path)?.lines() {
            #[derive(Deserialize)]
            struct Case { text: String, ids: Vec<u32> }
            let c: Case = serde_json::from_str(line)?;
            let got = tok.encode(c.text.as_str(), false).map_err(|e| anyhow::anyhow!(e))?;
            n += 1;
            if got.get_ids() != c.ids.as_slice() {
                bad_n += 1;
                if bad_n <= 3 { eprintln!("MISMATCH {:?}\n  python {:?}\n  rust   {:?}", c.text, c.ids, got.get_ids()); }
            }
        }
        println!("tokenizer selftest: {n} cases, {bad_n} mismatches");
        std::process::exit(if bad_n == 0 { 0 } else { 1 });
    }

    let menus: Vec<Menu> = cfg.menus.iter().map(|q| {
        let mut p = String::from("[");
        for id in &q.prefix_ids { let _ = write!(p, "{id},"); }
        Menu { n: q.n_options, temp: *cfg.temperature_by_type.get(&q.qtype).unwrap_or(&1.0), prefix_json: p }
    }).collect();
    let by_id = cfg.menus.iter().enumerate().map(|(i, q)| (q.id.clone(), i)).collect();
    let ids_json = serde_json::to_string(&cfg.letter_ids)?;
    let app = Arc::new(App {
        tok,
        tail: cfg.tail_text.clone(),
        question_format: cfg.question_format.clone(),
        by_id,
        letter_keys: cfg.letter_ids.iter().map(|i| format!("token_id:{i}")).collect(),
        body_head: format!("{{\"model\":{},\"prompt\":[", serde_json::to_string(&cfg.model)?),
        body_tail: format!("],\"max_tokens\":1,\"temperature\":0,\"logprobs\":1,\"logprob_token_ids\":{ids_json},\"return_tokens_as_token_ids\":true}}"),
        menus,
        backends: args.backends.iter().map(|u| Backend { url: format!("{}/v1/completions", u.trim_end_matches('/')), inflight: AtomicUsize::new(0) }).collect(),
        client: reqwest::Client::builder().pool_max_idle_per_host(1024).tcp_nodelay(true).build()?,
        slack: args.spill_slack,
    });

    // warm every engine: puts every options menu in each engine's prefix cache before traffic arrives
    for (i, b) in app.backends.iter().enumerate() {
        let all: Vec<usize> = (0..app.menus.len()).collect();
        let body = app.body(&all, &vec!["warm up"; all.len()], "warm up").map_err(|e| anyhow::anyhow!(e.1))?;
        let r = app.client.post(&b.url).header("content-type", "application/json").body(body).send().await?;
        anyhow::ensure!(r.status().is_success(), "warm-up of engine {i} failed: {}", r.text().await?);
        println!("engine {i} warmed: {}", b.url);
    }

    let router = Router::new().route("/decide", post(decide)).route("/health", get(health)).with_state(app);
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    println!("gateway listening on {}", args.listen);
    axum::serve(listener, router).await?;
    Ok(())
}

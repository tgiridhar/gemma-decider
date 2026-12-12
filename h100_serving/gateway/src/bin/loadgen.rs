//! Open-loop load generator: Poisson arrivals at a fixed rate of customer requests (each = one message with all
//! configured questions). Latency is measured from the scheduled arrival time, so queueing in the client counts.
use clap::Parser;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_distr::{Distribution, Exp};
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:9000/decide")]
    url: String,
    /// customer requests per second, comma separated; each rate is run for --duration seconds
    #[arg(long, value_delimiter = ',')]
    rates: Vec<f64>,
    #[arg(long, default_value_t = 20.0)]
    duration: f64,
    #[arg(long, default_value = "/home/ubuntu/gateway/messages.jsonl")]
    messages: String,
    /// questions sent with every request: [{"menu", "text"}, ...]
    #[arg(long, default_value = "/home/ubuntu/gateway/questions_example.json")]
    questions: String,
    /// do not append a random reference number to each message
    #[arg(long)]
    no_ref: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    #[derive(serde::Deserialize)]
    struct M { message: String }
    let msgs: Vec<String> = std::fs::read_to_string(&a.messages)?.lines()
        .map(|l| serde_json::from_str::<M>(l).map(|m| m.message)).collect::<Result<_, _>>()?;
    let questions = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&a.questions)?)?.to_string();
    let client = reqwest::Client::builder().pool_max_idle_per_host(4096).tcp_nodelay(true).timeout(Duration::from_secs(30)).build()?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    println!("{:>8} {:>9} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8}", "rate", "achieved", "errors", "p50 ms", "p90 ms", "p95 ms", "p99 ms", "max ms");
    for &rate in &a.rates {
        let exp = Exp::new(rate)?;
        let start = Instant::now();
        let mut next = 0.0f64;
        let mut tasks = Vec::new();
        while next < a.duration {
            let at = start + Duration::from_secs_f64(next);
            tokio::time::sleep_until(at.into()).await;
            // every request unique: a real message plus a random reference number
            let m = msgs.choose(&mut rng).unwrap();
            let msg = if a.no_ref { m.clone() } else { format!("{} (ref {})", m, rng.gen_range(100000..1000000)) };
            let body = format!("{{\"message\":{},\"questions\":{}}}", serde_json::to_string(&msg)?, questions);
            let c = client.clone();
            let url = a.url.clone();
            tasks.push(tokio::spawn(async move {
                let ok = match c.post(&url).header("content-type", "application/json").body(body).send().await {
                    Ok(r) => { let s = r.status().is_success(); let _ = r.bytes().await; s }
                    Err(_) => false,
                };
                (ok, at.elapsed().as_secs_f64() * 1000.0, Instant::now())
            }));
            next += exp.sample(&mut rng);
        }
        let mut lat = Vec::new();
        let (mut errors, mut last) = (0usize, start);
        for t in tasks {
            let (ok, ms, done) = t.await?;
            if ok { lat.push(ms); } else { errors += 1; }
            last = last.max(done);
        }
        lat.sort_by(|x, y| x.total_cmp(y));
        let p = |q: f64| if lat.is_empty() { f64::NAN } else { lat[((q * (lat.len() - 1) as f64).round()) as usize] };
        let achieved = lat.len() as f64 / (last - start).as_secs_f64();
        println!("{:>8.1} {:>9.1} {:>6} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1}", rate, achieved, errors, p(0.5), p(0.9), p(0.95), p(0.99), p(1.0));
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    Ok(())
}

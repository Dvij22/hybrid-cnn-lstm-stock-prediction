import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchIndiaMarket, fetchJob, fetchTickers, startJob } from "./api.js";

const FALLBACK_TICKERS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM"];
const FALLBACK_INDIA = [
  { symbol: "^NSEI", label: "NIFTY 50", kind: "index", trainable: false },
  { symbol: "^BSESN", label: "SENSEX", kind: "index", trainable: false },
  { symbol: "RELIANCE.NS", label: "RELIANCE", kind: "stock", trainable: true },
  { symbol: "TCS.NS", label: "TCS", kind: "stock", trainable: true },
  { symbol: "INFY.NS", label: "INFY", kind: "stock", trainable: true },
  { symbol: "HDFCBANK.NS", label: "HDFC BANK", kind: "stock", trainable: true },
  { symbol: "ICICIBANK.NS", label: "ICICI BANK", kind: "stock", trainable: true },
  { symbol: "SBIN.NS", label: "SBIN", kind: "stock", trainable: true },
];

function currencySymbol(ticker) {
  if (!ticker) return "$";
  if (ticker.endsWith(".NS") || ticker.endsWith(".BO")) return "₹";
  return "$";
}

function money(value, ticker) {
  return `${currencySymbol(ticker)}${Number(value).toFixed(2)}`;
}

function quotePrice(quote) {
  if (quote.price == null) return "—";
  if (quote.kind === "index") return Number(quote.price).toLocaleString("en-IN", { maximumFractionDigits: 2 });
  return `₹${Number(quote.price).toFixed(2)}`;
}

function signedMoney(value, ticker) {
  const number = Number(value);
  return `${number >= 0 ? "+" : "-"}${currencySymbol(ticker)}${Math.abs(number).toFixed(2)}`;
}

function signed(value, digits = 2) {
  const number = Number(value);
  return `${number >= 0 ? "+" : ""}${number.toFixed(digits)}`;
}

function heatColor(value) {
  const clamped = Math.max(-1, Math.min(1, value));
  if (clamped >= 0) {
    const t = clamped;
    return `rgba(31, 122, 108, ${0.12 + t * 0.72})`;
  }
  const t = Math.abs(clamped);
  return `rgba(176, 74, 58, ${0.12 + t * 0.72})`;
}

function MetricCard({ label, value, hint }) {
  return (
    <article className="metric-card">
      <p>{label}</p>
      <strong>{value}</strong>
      <span>{hint}</span>
    </article>
  );
}

function ChartCard({ title, note, children }) {
  return (
    <section className="panel">
      <header className="panel-head">
        <h2>{title}</h2>
        {note ? <p>{note}</p> : null}
      </header>
      {children}
    </section>
  );
}

export default function App() {
  const [popular, setPopular] = useState(FALLBACK_TICKERS);
  const [ticker, setTicker] = useState("AAPL");
  const [job, setJob] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [indiaQuotes, setIndiaQuotes] = useState(FALLBACK_INDIA);
  const [indiaUpdated, setIndiaUpdated] = useState("");
  const busy = job && (job.status === "queued" || job.status === "running");

  useEffect(() => {
    fetchTickers()
      .then((payload) => {
        if (payload.popular?.length) setPopular(payload.popular);
        if (payload.default) setTicker(payload.default);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function loadIndia() {
      try {
        const payload = await fetchIndiaMarket();
        if (!cancelled && payload.quotes?.length) {
          setIndiaQuotes(payload.quotes);
          setIndiaUpdated(payload.updated || "");
        }
      } catch {
        if (!cancelled) setIndiaQuotes(FALLBACK_INDIA);
      }
    }
    loadIndia();
    const timer = setInterval(loadIndia, 60000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!job?.id || job.status === "done" || job.status === "error") return undefined;
    const timer = setInterval(async () => {
      try {
        const next = await fetchJob(job.id);
        setJob(next);
        if (next.status === "done") {
          setResult(next.result);
          setError("");
        }
        if (next.status === "error") {
          setError(next.error || next.detail || "Training failed.");
        }
      } catch (err) {
        setError(err.message);
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [job]);

  async function handleTrain(event) {
    event.preventDefault();
    const nextTicker = ticker.trim().toUpperCase();
    if (!nextTicker) {
      setError("Enter a ticker first.");
      return;
    }
    setError("");
    try {
      const started = await startJob(nextTicker);
      setTicker(nextTicker);
      setJob({ ...started, status: "queued", percent: 0, detail: "Queued a fresh training run" });
    } catch (err) {
      setError(err.message);
    }
  }

  const forecastChart = useMemo(() => {
    if (!result?.forecast) return [];
    const history = result.forecast.history.map((row) => ({
      date: row.date,
      actual: row.close,
      forecast: null,
    }));
    if (history.length) {
      history[history.length - 1].forecast = history[history.length - 1].actual;
    }
    const future = result.forecast.predictions.map((row) => ({
      date: row.date,
      actual: null,
      forecast: row.price,
    }));
    return [...history, ...future];
  }, [result]);

  const lossChart = useMemo(() => {
    if (!result?.loss) return [];
    return result.loss.train.map((train, index) => ({
      epoch: index + 1,
      train,
      val: result.loss.val[index],
    }));
  }, [result]);

  const histogram = useMemo(() => {
    const samples = result?.single_day?.mc_samples || [];
    if (!samples.length) return [];
    const min = Math.min(...samples);
    const max = Math.max(...samples);
    const bins = 16;
    const width = (max - min) / bins || 1;
    const counts = Array.from({ length: bins }, (_, index) => ({
      price: Number((min + width * (index + 0.5)).toFixed(2)),
      count: 0,
    }));
    samples.forEach((sample) => {
      const index = Math.min(bins - 1, Math.floor((sample - min) / width));
      counts[index].count += 1;
    });
    return counts;
  }, [result]);

  return (
    <div className="page">
      <header className="hero">
        <div className="hero-copy">
          <p className="eyebrow">CPSC 461 · hybrid CNN-LSTM</p>
          <h1>Pick a stock, retrain, then read the forecast.</h1>
          <p className="lede">
            Each run downloads five years of daily prices, trains a new model for that ticker, and
            shows past test performance beside a 7-day forecast. This is a learning project, not
            investment advice.
          </p>
        </div>
        <aside className="india-board" aria-label="Indian stock market ticker">
          <div className="india-board-head">
            <p className="eyebrow">Indian market</p>
            <span>{indiaUpdated ? `As of ${indiaUpdated}` : "NSE / BSE"}</span>
          </div>
          <ul>
            {indiaQuotes.map((quote) => {
              const change = quote.change_pct;
              const tone = change == null ? "" : change >= 0 ? "up" : "down";
              const content = (
                <>
                  <span className="quote-name">
                    <strong>{quote.label}</strong>
                    <em>{quote.symbol}</em>
                  </span>
                  <span className="quote-price">{quotePrice(quote)}</span>
                  <span className={`quote-change ${tone}`}>
                    {change == null ? "—" : `${signed(change)}%`}
                  </span>
                </>
              );
              return (
                <li key={quote.symbol}>
                  {quote.trainable ? (
                    <button
                      type="button"
                      className={quote.symbol === ticker ? "quote-row active" : "quote-row"}
                      onClick={() => setTicker(quote.symbol)}
                      disabled={busy}
                    >
                      {content}
                    </button>
                  ) : (
                    <div className="quote-row index">{content}</div>
                  )}
                </li>
              );
            })}
          </ul>
          <p className="india-note">Click an NSE stock to load it into the ticker box.</p>
        </aside>
      </header>

      <form className="controls" onSubmit={handleTrain}>
        <label>
          Ticker
          <input
            value={ticker}
            onChange={(event) => setTicker(event.target.value.toUpperCase())}
            placeholder="AAPL or RELIANCE.NS"
            disabled={busy}
          />
        </label>
        <button type="submit" disabled={busy}>
          {busy ? "Training…" : "Retrain model"}
        </button>
        <div className="chips">
          {popular.map((symbol) => (
            <button
              key={symbol}
              type="button"
              className={symbol === ticker ? "chip active" : "chip"}
              onClick={() => setTicker(symbol)}
              disabled={busy}
            >
              {symbol}
            </button>
          ))}
        </div>
      </form>

      {busy ? (
        <section className="panel progress-panel">
          <div className="progress-copy">
            <strong>{job.detail || "Training"}</strong>
            <span>{job.percent || 0}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${job.percent || 0}%` }} />
          </div>
          <p>Training, SHAP, and news can take a few minutes. The page updates as each stage finishes.</p>
        </section>
      ) : null}

      {error ? <p className="error">{error}</p> : null}

      {!result && !busy ? (
        <section className="panel empty">
          <h2>No run yet</h2>
          <p>Choose a ticker and retrain. Results stay on this page until the next run finishes.</p>
        </section>
      ) : null}

      {result ? (
        <>
          <section className="run-meta">
            <div>
              <p className="eyebrow">Latest run</p>
              <h2>
                {result.ticker} · last close {money(result.last_close, result.ticker)}
              </h2>
              <p>
                History through {result.last_date}. Window {result.window_size} days. The model was
                trained from scratch for this ticker.
              </p>
            </div>
          </section>

          <section className="metrics">
            <MetricCard label="R²" value={result.metrics.r2.toFixed(4)} hint="Closer to 1 means the predicted path followed actual prices more tightly." />
            <MetricCard label="MAPE" value={`${result.metrics.mape.toFixed(2)}%`} hint="Average miss as a percent of the stock price." />
            <MetricCard label="Average price error" value={money(result.metrics.mae, result.ticker)} hint="Average miss in the stock’s own currency on the test days." />
            <MetricCard label="Directional accuracy" value={`${result.metrics.directional_accuracy.toFixed(2)}%`} hint="How often up versus down was right. Near 50% is close to guessing." />
          </section>

          <ChartCard
            title="Future forecast"
            note="The solid line is recent actual closes. The dashed line is the next 7 trading days. Later days reuse guessed bars, so they are less reliable than day 1."
          >
            <div className="chart">
              <ResponsiveContainer width="100%" height={320}>
                <ComposedChart data={forecastChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                  <XAxis dataKey="date" minTickGap={28} />
                  <YAxis domain={["auto", "auto"]} tickFormatter={(value) => money(value, result.ticker)} />
                  <Tooltip formatter={(value) => (value == null ? "—" : money(value, result.ticker))} />
                  <Legend />
                  <Line type="monotone" dataKey="actual" name="Actual close" stroke="#1f7a6c" strokeWidth={2} dot={false} connectNulls={false} />
                  <Line type="monotone" dataKey="forecast" name="Forecast" stroke="#c9842a" strokeWidth={2} strokeDasharray="6 4" dot={{ r: 3 }} connectNulls />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Day</th>
                    <th>Date</th>
                    <th>Predicted close</th>
                    <th>Change</th>
                  </tr>
                </thead>
                <tbody>
                  {result.forecast.predictions.map((row) => (
                    <tr key={row.date}>
                      <td>{row.day}</td>
                      <td>
                        {row.date} · {row.weekday}
                      </td>
                      <td>{money(row.price, result.ticker)}</td>
                      <td className={row.change >= 0 ? "up" : "down"}>
                        {signedMoney(row.change, result.ticker)} ({signed(row.change_pct)}%)
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </ChartCard>

          <div className="split">
            <ChartCard
              title="Past prediction performance"
              note="These are chronological test days the model did not train on. The predicted line should follow the actual path if the fit is strong."
            >
              <div className="chart">
                <ResponsiveContainer width="100%" height={320}>
                  <LineChart data={result.past}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                    <XAxis dataKey="date" minTickGap={28} />
                    <YAxis domain={["auto", "auto"]} tickFormatter={(value) => money(value, result.ticker)} />
                    <Tooltip formatter={(value) => money(value, result.ticker)} />
                    <Legend />
                    <Line type="monotone" dataKey="actual" name="Actual" stroke="#1f7a6c" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="predicted" name="Predicted" stroke="#c9842a" strokeWidth={2} strokeDasharray="6 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard
              title="Training and validation loss"
              note="Training loss should fall as the model learns. Validation loss shows how well that learning carries over to later days."
            >
              <div className="chart">
                <ResponsiveContainer width="100%" height={320}>
                  <LineChart data={lossChart}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                    <XAxis dataKey="epoch" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="train" name="Train loss" stroke="#b04a3a" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="val" name="Val loss" stroke="#3d6f9e" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          </div>

          {result.eda ? (
            <div className="split">
              <ChartCard title="Feature correlation" note="How the main inputs moved together over the downloaded history.">
                <div className="heatmap">
                  <div className="heat-row heat-head">
                    <span />
                    {result.eda.correlation.labels.map((label) => (
                      <span key={label}>{label}</span>
                    ))}
                  </div>
                  {result.eda.correlation.matrix.map((row, rowIndex) => (
                    <div className="heat-row" key={result.eda.correlation.labels[rowIndex]}>
                      <span>{result.eda.correlation.labels[rowIndex]}</span>
                      {row.map((value, colIndex) => (
                        <span key={`${rowIndex}-${colIndex}`} style={{ background: heatColor(value) }}>
                          {value.toFixed(2)}
                        </span>
                      ))}
                    </div>
                  ))}
                </div>
              </ChartCard>

              <ChartCard title="Recent price and RSI" note="RSI above 70 is often read as stretched to the upside. Below 30 is often read as stretched to the downside.">
                <div className="chart">
                  <ResponsiveContainer width="100%" height={280}>
                    <ComposedChart data={result.eda.recent}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                      <XAxis dataKey="date" minTickGap={28} />
                      <YAxis yAxisId="price" domain={["auto", "auto"]} />
                      <YAxis yAxisId="rsi" orientation="right" domain={[0, 100]} />
                      <Tooltip />
                      <Legend />
                      <Line yAxisId="price" type="monotone" dataKey="close" name="Close" stroke="#2b2a28" strokeWidth={2} dot={false} />
                      <Line yAxisId="rsi" type="monotone" dataKey="rsi" name="RSI" stroke="#6b4ea0" strokeWidth={2} dot={false} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>
            </div>
          ) : null}

          {result.shap ? (
            <ChartCard title="SHAP feature importance" note="Larger bars moved the prediction more. Recent price fields usually rank highest.">
              <div className="chart">
                <ResponsiveContainer width="100%" height={320}>
                  <BarChart data={result.shap} layout="vertical" margin={{ left: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                    <XAxis type="number" />
                    <YAxis type="category" dataKey="feature" width={100} />
                    <Tooltip />
                    <Bar dataKey="importance" name="Mean |SHAP|" fill="#1f7a6c" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          ) : null}

          {result.single_day ? (
            <div className="split">
              <ChartCard
                title={`Single-day explanation · test day ${result.single_day.day_index}`}
                note={result.single_day.date ? `This panel is for ${result.single_day.date}.` : "Feature impact on one held-out day."}
              >
                <div className="explain-stats">
                  <p>
                    Predicted <strong>{money(result.single_day.predicted, result.ticker)}</strong>
                  </p>
                  <p>
                    Actual <strong>{money(result.single_day.actual, result.ticker)}</strong>
                  </p>
                  <p>
                    90% range{" "}
                    <strong>
                      {money(result.single_day.low, result.ticker)} – {money(result.single_day.high, result.ticker)}
                    </strong>
                  </p>
                </div>
                <p className="narrative">{result.single_day.narrative}</p>
                <div className="chart">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={result.single_day.impacts} layout="vertical" margin={{ left: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                      <XAxis type="number" />
                      <YAxis type="category" dataKey="feature" width={100} />
                      <Tooltip />
                      <Bar dataKey="impact" name="Scaled impact" fill="#c9842a" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>

              <ChartCard title="Monte Carlo dropout uncertainty" note="The model is sampled many times with dropout left on. A wider pile of prices means less confidence.">
                <div className="chart">
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={histogram}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#d7cfc2" />
                      <XAxis dataKey="price" />
                      <YAxis allowDecimals={false} />
                      <Tooltip />
                      <Bar dataKey="count" name="Samples" fill="#3d6f9e" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>
            </div>
          ) : null}

          {result.forecast?.articles ? (
            <ChartCard title="News sentiment" note="Headlines are collected from Yahoo Finance and Google News. VADER scores them. The local language model reads them together and returns UP, DOWN, or UNCERTAIN.">
              <div className="news-summary">
                <p>
                  Next-day model call:{" "}
                  <strong>{result.forecast.predictions[0]?.change >= 0 ? "UP" : "DOWN"}</strong>
                </p>
                <p>
                  VADER overall: <strong>{result.forecast.vader_overall}</strong> ({signed(result.forecast.vader_average, 3)})
                </p>
                <p>
                  LLM verdict: <strong>{result.forecast.llm_verdict}</strong>
                </p>
              </div>
              {result.forecast.news_sources ? (
                <p className="news-sources">
                  {[result.forecast.news_sources.yahoo, result.forecast.news_sources.google].filter(Boolean).join(" ")}
                </p>
              ) : null}
              <ul className="news-list">
                {result.forecast.articles.length ? (
                  result.forecast.articles.map((article) => (
                    <li key={`${article.source}-${article.title}-${article.published}`}>
                      <strong>{article.title}</strong>
                      <span>
                        {[article.source, article.publisher, article.published].filter(Boolean).join(" · ")} · VADER {article.vader.label} (
                        {signed(article.vader.compound, 3)})
                      </span>
                    </li>
                  ))
                ) : (
                  <li>No headlines were returned from Yahoo Finance or Google News.</li>
                )}
              </ul>
            </ChartCard>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

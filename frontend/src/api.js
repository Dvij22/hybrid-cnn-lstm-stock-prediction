async function readJson(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload.detail || "Request failed.";
    throw new Error(typeof detail === "string" ? detail : "Request failed.");
  }
  return payload;
}

export async function fetchTickers() {
  return readJson(await fetch("/api/tickers"));
}

export async function fetchIndiaMarket() {
  return readJson(await fetch("/api/market/india"));
}

export async function startJob(ticker) {
  return readJson(
    await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticker }),
    })
  );
}

export async function fetchJob(jobId) {
  return readJson(await fetch(`/api/jobs/${jobId}`));
}

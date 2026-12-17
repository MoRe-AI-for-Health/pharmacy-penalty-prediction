import type { DecisionPayload, ReviewTableResponse } from "./types"

// The API always runs locally (see api.py's docstring), never a remote
// address. In the `npm run dev` setup, the frontend (port 5173) and API
// (port 8000) are separate processes, so it needs the full address. In
// the production build, api.py serves this frontend itself from the same
// process/port, so a relative path (same origin) just works, no
// hardcoded address needed.
const API_BASE = import.meta.env.VITE_API_BASE ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")

export async function fetchReviewTable(
  weekStart: string,
  weekEnd: string,
): Promise<ReviewTableResponse> {
  const url = `${API_BASE}/review-table?week_start=${weekStart}&week_end=${weekEnd}`
  const res = await fetch(url)
  if (!res.ok) {
    throw new Error(`Failed to load review table (${res.status})`)
  }
  return res.json()
}

export async function saveDecision(
  payload: DecisionPayload,
): Promise<{ id: number }> {
  const res = await fetch(`${API_BASE}/decisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail ?? `Failed to save decision (${res.status})`)
  }
  return res.json()
}

export async function fetchDecisions(batchWeek: string) {
  const res = await fetch(`${API_BASE}/decisions?batch_week=${batchWeek}`)
  if (!res.ok) throw new Error(`Failed to load decisions (${res.status})`)
  return res.json() as Promise<{ count: number; rows: Record<string, unknown>[] }>
}

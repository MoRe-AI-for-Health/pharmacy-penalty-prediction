import { useEffect, useState } from "react"
import type { ReviewRow } from "../types"
import { fetchReviewTable } from "../api"
import ReviewTable from "../components/ReviewTable"
import AppHeader from "../components/AppHeader"

interface Props {
  onHome: () => void
}

function addDays(dateStr: string, days: number): string {
  const d = new Date(dateStr + "T00:00:00")
  d.setDate(d.getDate() + days)
  return d.toISOString().slice(0, 10)
}

export default function PredictOrders({ onHome }: Props) {
  const [weekStart, setWeekStart] = useState("2026-03-16")
  const [rows, setRows] = useState<ReviewRow[]>([])
  const [status, setStatus] = useState<"idle" | "loading" | "loaded" | "error">("idle")
  const [errorMsg, setErrorMsg] = useState("")

  const weekEnd = addDays(weekStart, 7)

  async function loadWeek() {
    setStatus("loading")
    setErrorMsg("")
    try {
      const data = await fetchReviewTable(weekStart, weekEnd)
      setRows(data.rows)
      setStatus("loaded")
    } catch (e) {
      setStatus("error")
      setErrorMsg(e instanceof Error ? e.message : "Failed to load")
    }
  }

  useEffect(() => {
    loadWeek()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const violationCount = rows.filter((r) => r.selection_reason === "chronic_override").length
  const avgRisk =
    rows.length > 0 ? rows.reduce((sum, r) => sum + r.risk_pct, 0) / rows.length : 0
  const totalPenaltySek = rows.reduce((sum, r) => sum + (r.penalty_sek ?? 0), 0)

  return (
    <div className="min-h-screen bg-slate-50">
      <AppHeader onHome={onHome} />

      <main className="mx-auto max-w-7xl px-6 py-6">
        <div className="mb-6 flex flex-wrap items-end gap-4">
          <div>
            <label className="block text-xs font-medium uppercase tracking-wide text-slate-500">
              Week starting
            </label>
            <input
              type="date"
              value={weekStart}
              onChange={(e) => setWeekStart(e.target.value)}
              className="mt-1 rounded-md border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-slate-400"
            />
          </div>
          <button
            onClick={loadWeek}
            disabled={status === "loading"}
            className="rounded-md bg-slate-800 px-4 py-1.5 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-50"
          >
            {status === "loading" ? "Loading…" : "Load week"}
          </button>

          {status === "loaded" && (
            <div className="ml-auto flex gap-6">
              <Stat label="Flagged orders" value={rows.length.toString()} />
              <Stat label="Chronic overrides" value={violationCount.toString()} />
              <Stat label="Avg. risk" value={`${(avgRisk * 100).toFixed(1)}%`} />
              <Stat
                label="Real penalty this week"
                value={`${totalPenaltySek.toLocaleString(undefined, { maximumFractionDigits: 2 })} SEK`}
              />
            </div>
          )}
        </div>

        {status === "loading" && (
          <div className="rounded-lg border border-slate-200 bg-white p-10 text-center text-slate-500">
            Running the pipeline for this week, first load can take a while…
          </div>
        )}

        {status === "error" && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {errorMsg}. Is the API running?
          </div>
        )}

        {status === "loaded" && <ReviewTable rows={rows} />}
      </main>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="text-right">
      <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
      <div className="text-lg font-semibold text-slate-800">{value}</div>
    </div>
  )
}

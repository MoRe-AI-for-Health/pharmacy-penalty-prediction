import { useMemo, useState } from "react"
import type { ReviewRow } from "../types"
import RiskBadge from "./RiskBadge"
import RootCauseBadge from "./RootCauseBadge"
import DecisionControl from "./DecisionControl"

interface Props {
  rows: ReviewRow[]
}

type SortKey = "rank" | "risk_pct" | "times_penalized" | "penalty_sek"

const COLUMN_LABELS: Record<SortKey, string> = {
  rank: "Rank",
  risk_pct: "Risk %",
  times_penalized: "Times Penalized",
  // Real flat fee (18.50 SEK per violated line, verified against every
  // real penalty on record), not an estimate, label says so plainly.
  penalty_sek: "Real Penalty",
}

function fmtNum(v: number | null, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—"
  return v.toLocaleString(undefined, { maximumFractionDigits: digits })
}

function fmtDate(v: string | null): string {
  if (!v) return "—"
  return v.slice(0, 10)
}

export default function ReviewTable({ rows }: Props) {
  const [sortKey, setSortKey] = useState<SortKey>("rank")
  const [sortAsc, setSortAsc] = useState(true)

  const sorted = useMemo(() => {
    const copy = [...rows]
    copy.sort((a, b) => {
      const av = a[sortKey] ?? 0
      const bv = b[sortKey] ?? 0
      return sortAsc ? Number(av) - Number(bv) : Number(bv) - Number(av)
    })
    return copy
  }, [rows, sortKey, sortAsc])

  function toggleSort(key: SortKey) {
    if (key === sortKey) {
      setSortAsc(!sortAsc)
    } else {
      setSortKey(key)
      setSortAsc(true)
    }
  }

  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white shadow-sm">
      <table className="min-w-full divide-y divide-slate-200 text-sm">
        <thead className="bg-slate-50">
          <tr>
            {(Object.keys(COLUMN_LABELS) as SortKey[]).map((key) => (
              <th
                key={key}
                onClick={() => toggleSort(key)}
                className="cursor-pointer select-none px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-slate-500 hover:text-slate-800"
              >
                {COLUMN_LABELS[key]}
                {sortKey === key ? (sortAsc ? " ↑" : " ↓") : ""}
              </th>
            ))}
            <th className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">Product</th>
            <th className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">Root Cause</th>
            <th className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">BB Rule</th>
            <th className="px-4 py-3 text-right text-xs font-semibold uppercase tracking-wide text-slate-500">Pack Size</th>
            <th className="px-4 py-3 text-right text-xs font-semibold uppercase tracking-wide text-slate-500">Ordered</th>
            <th className="px-4 py-3 text-right text-xs font-semibold uppercase tracking-wide text-slate-500">Suggested</th>
            <th className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">Decision</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {sorted.map((row) => (
            <tr key={`${row.ProductID_std}-${row.PharmacyID}-${row.OrderDate}`} className="hover:bg-slate-50">
              <td className="px-4 py-3 tabular-nums text-slate-500">{row.rank}</td>
              <td className="px-4 py-3"><RiskBadge riskPct={row.risk_pct} /></td>
              <td className="px-4 py-3 tabular-nums text-slate-700">{fmtNum(row.times_penalized)}</td>
              <td className="px-4 py-3 tabular-nums text-slate-700">
                {row.penalty_sek != null ? `${fmtNum(row.penalty_sek, 2)} SEK` : "—"}
              </td>
              <td className="px-4 py-3">
                <div className="font-medium text-slate-800">{row.ProductName}</div>
                <div className="text-xs text-slate-400">
                  {row.current_supplier ?? "—"} · Pharmacy {row.PharmacyID} · {fmtDate(row.OrderDate)}
                </div>
              </td>
              <td className="px-4 py-3"><RootCauseBadge rootCause={row.root_cause} /></td>
              <td className="px-4 py-3">
                <span
                  className={
                    row.bb_status_now === "FAIL"
                      ? "font-medium text-red-600"
                      : row.bb_status_now === "PASS"
                      ? "font-medium text-emerald-600"
                      : "text-slate-400"
                  }
                >
                  {row.bb_status_now}
                </span>
              </td>
              <td className="px-4 py-3 text-right tabular-nums text-slate-700">{fmtNum(row.current_bpack)}</td>
              <td className="px-4 py-3 text-right tabular-nums text-slate-700">{fmtNum(row.OrderedQty)}</td>
              <td className="px-4 py-3 text-right tabular-nums font-medium text-slate-900">
                {fmtNum(row.suggested_qty)}
              </td>
              <td className="px-4 py-3"><DecisionControl row={row} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

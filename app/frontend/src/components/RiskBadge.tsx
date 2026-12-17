interface Props {
  riskPct: number
}

// Bands are relative to what real data actually produces (see
// weekly_batch_test.py): scores in this app cluster roughly 0.10-0.30,
// since this is already a filtered top-100 list, not the full order
// stream. Thresholds are a starting point, not a scientific cutoff.
function bandFor(riskPct: number): { label: string; classes: string } {
  if (riskPct >= 0.22) {
    return { label: "High", classes: "bg-red-50 text-red-700 ring-red-200" }
  }
  if (riskPct >= 0.15) {
    return { label: "Medium", classes: "bg-amber-50 text-amber-700 ring-amber-200" }
  }
  return { label: "Lower", classes: "bg-slate-100 text-slate-600 ring-slate-200" }
}

export default function RiskBadge({ riskPct }: Props) {
  const { label, classes } = bandFor(riskPct)
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${classes}`}>
      <span className="tabular-nums">{(riskPct * 100).toFixed(1)}%</span>
      <span className="opacity-70">{label}</span>
    </span>
  )
}

import { useState } from "react"
import type { Decision, ReviewRow } from "../types"
import { saveDecision } from "../api"

interface Props {
  row: ReviewRow
}

export default function DecisionControl({ row }: Props) {
  const hasSuggestion = row.suggested_qty !== null && row.suggested_qty !== undefined

  const [decision, setDecision] = useState<Decision>(
    hasSuggestion ? "accept_suggestion" : "keep_original",
  )
  const [customQty, setCustomQty] = useState<string>("")
  const [status, setStatus] = useState<"idle" | "saving" | "saved" | "error">("idle")
  const [errorMsg, setErrorMsg] = useState<string>("")

  async function handleSave() {
    setStatus("saving")
    setErrorMsg("")
    try {
      const finalQty =
        decision === "custom" ? Number(customQty) : undefined
      if (decision === "custom" && (customQty === "" || Number.isNaN(finalQty))) {
        throw new Error("Enter a quantity for a custom decision")
      }
      await saveDecision({
        batch_week: row.batch_week,
        product_id: row.ProductID_std,
        decision,
        pharmacy_id: row.PharmacyID,
        product_name: row.ProductName,
        order_date: row.OrderDate,
        risk_pct: row.risk_pct,
        root_cause: row.root_cause,
        ordered_qty: row.OrderedQty,
        suggested_qty: row.suggested_qty,
        final_qty: finalQty,
      })
      setStatus("saved")
    } catch (e) {
      setStatus("error")
      setErrorMsg(e instanceof Error ? e.message : "Failed to save")
    }
  }

  if (status === "saved") {
    return (
      <span className="inline-flex items-center gap-1.5 text-sm text-emerald-700">
        <span aria-hidden>✓</span> Saved
      </span>
    )
  }

  // No suggested_qty means the app deliberately isn't offering a fix,
  // either the order is already fine (bb_status_now === "PASS", exempt
  // from the rule right now), or the product's ID couldn't be verified
  // (identity_uncertain). Either way, "Accept suggestion" would be
  // accepting nothing, remove it as an option rather than let it save a
  // blank quantity (real bug found 2026-08-24 by using the live app).
  if (!hasSuggestion) {
    const message =
      row.bb_status_now === "PASS"
        ? "No action needed"
        : "Cannot verify, pack size unconfirmed"
    return (
      <div className="flex items-center gap-2">
        <span className="text-sm text-slate-400">{message}</span>
        <select
          value={decision}
          onChange={(e) => setDecision(e.target.value as Decision)}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-slate-400"
        >
          <option value="keep_original">Keep original</option>
          <option value="custom">Custom</option>
        </select>
        {decision === "custom" && (
          <input
            type="number"
            value={customQty}
            onChange={(e) => setCustomQty(e.target.value)}
            placeholder="Qty"
            className="w-20 rounded-md border border-slate-300 px-2 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-slate-400"
          />
        )}
        <button
          onClick={handleSave}
          disabled={status === "saving"}
          className="rounded-md bg-slate-800 px-3 py-1 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-50"
        >
          {status === "saving" ? "Saving…" : "Save"}
        </button>
        {status === "error" && <span className="text-xs text-red-600">{errorMsg}</span>}
      </div>
    )
  }

  return (
    <div className="flex items-center gap-2">
      <select
        value={decision}
        onChange={(e) => setDecision(e.target.value as Decision)}
        className="rounded-md border border-slate-300 bg-white px-2 py-1 text-sm text-slate-700 focus:outline-none focus:ring-2 focus:ring-slate-400"
      >
        <option value="accept_suggestion">Accept suggestion</option>
        <option value="keep_original">Keep original</option>
        <option value="custom">Custom</option>
      </select>
      {decision === "custom" && (
        <input
          type="number"
          value={customQty}
          onChange={(e) => setCustomQty(e.target.value)}
          placeholder="Qty"
          className="w-20 rounded-md border border-slate-300 px-2 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-slate-400"
        />
      )}
      <button
        onClick={handleSave}
        disabled={status === "saving"}
        className="rounded-md bg-slate-800 px-3 py-1 text-sm font-medium text-white hover:bg-slate-700 disabled:opacity-50"
      >
        {status === "saving" ? "Saving…" : "Save"}
      </button>
      {status === "error" && (
        <span className="text-xs text-red-600">{errorMsg}</span>
      )}
    </div>
  )
}

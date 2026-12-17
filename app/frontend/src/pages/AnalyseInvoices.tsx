import AppHeader from "../components/AppHeader"

interface Props {
  onHome: () => void
}

export default function AnalyseInvoices({ onHome }: Props) {
  return (
    <div className="min-h-screen bg-slate-50">
      <AppHeader onHome={onHome} />

      <main className="mx-auto max-w-3xl px-6 py-20 text-center">
        <div className="mx-auto mb-6 flex h-14 w-14 items-center justify-center rounded-xl bg-amber-100 text-amber-700">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M3 12a9 9 0 1 0 3-6.7M3 4v4h4M12 8v4l3 2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </div>
        <h2 className="text-xl font-semibold text-slate-900">Not built yet</h2>
        <p className="mx-auto mt-3 max-w-lg text-sm leading-relaxed text-slate-500">
          This will be a monthly diagnostic: given that month's real invoice file and the updated
          Oriola master table, it'll show what actually drove penalties, surface any new patterns,
          and check whether last month's suggestions in the Predict New Orders view actually held up
          against the real outcomes.
        </p>
        <p className="mx-auto mt-4 max-w-lg text-sm text-slate-400">
          It reuses the same lookup and root-cause logic already built for the prediction side, just
          pointed at real invoices instead of upcoming orders.
        </p>
        <button
          onClick={onHome}
          className="mt-8 rounded-md border border-slate-300 px-4 py-2 text-sm text-slate-600 hover:bg-slate-50"
        >
          ← Back home
        </button>
      </main>
    </div>
  )
}

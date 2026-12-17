import AppHeader from "../components/AppHeader"

interface Props {
  onSelect: (page: "predict" | "analyse") => void
}

export default function Home({ onSelect }: Props) {
  return (
    <div className="min-h-screen bg-slate-50">
      <AppHeader />

      <main className="mx-auto max-w-5xl px-6 py-16">
        <div className="mb-12 text-center">
          <h2 className="text-2xl font-semibold text-slate-900">What do you want to do?</h2>
          <p className="mt-2 text-sm text-slate-500">
            Two views into the same real data, one looks forward, one looks back.
          </p>
        </div>

        <div className="grid gap-6 sm:grid-cols-2">
          <button
            onClick={() => onSelect("predict")}
            className="group flex flex-col items-start rounded-2xl border border-slate-200 bg-white p-8 text-left shadow-sm transition hover:-translate-y-0.5 hover:border-slate-300 hover:shadow-md"
          >
            <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-xl bg-slate-900 text-white">
              <ArrowUpRightIcon />
            </div>
            <h3 className="text-lg font-semibold text-slate-900">Predict New Orders</h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-500">
              Score this week's orders, flag the 100 riskiest, and suggest a corrected quantity for
              each one before it's submitted.
            </p>
            <span className="mt-6 text-sm font-medium text-slate-900 group-hover:underline">
              Open →
            </span>
          </button>

          <div className="relative flex flex-col items-start rounded-2xl border border-dashed border-slate-300 bg-white/60 p-8 text-left opacity-90">
            <span className="absolute right-6 top-6 rounded-full bg-amber-100 px-2.5 py-1 text-xs font-medium text-amber-700">
              Coming soon
            </span>
            <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-xl bg-slate-200 text-slate-500">
              <ClockRewindIcon />
            </div>
            <h3 className="text-lg font-semibold text-slate-900">Analyse Invoices</h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-500">
              Monthly diagnostic: what actually drove penalties last month, any new patterns, and
              whether last month's suggestions actually helped.
            </p>
            <button
              onClick={() => onSelect("analyse")}
              className="mt-6 text-sm font-medium text-slate-500 hover:underline"
            >
              See status →
            </button>
          </div>
        </div>
      </main>
    </div>
  )
}

function ArrowUpRightIcon() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M7 17L17 7M17 7H8M17 7V16" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function ClockRewindIcon() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path
        d="M3 12a9 9 0 1 0 3-6.7M3 4v4h4M12 8v4l3 2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

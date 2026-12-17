interface Props {
  onHome?: () => void
}

export default function AppHeader({ onHome }: Props) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
        <button
          onClick={onHome}
          disabled={!onHome}
          className="flex items-center gap-3 text-left disabled:cursor-default"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-sm font-bold text-white">
            PR
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight text-slate-900">
              Penalty Review Copilot
            </h1>
            <p className="text-xs text-slate-500">
              Advisory only · No automatic changes to RELEX or the ERP · Runs entirely on this machine
            </p>
          </div>
        </button>
        {onHome && (
          <button
            onClick={onHome}
            className="rounded-md border border-slate-300 px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-50"
          >
            ← Home
          </button>
        )}
      </div>
    </header>
  )
}

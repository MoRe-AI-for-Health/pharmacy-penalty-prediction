interface Props {
  rootCause: string
}

const STYLES: Record<string, string> = {
  "Chronic Ordering": "bg-purple-50 text-purple-700 ring-purple-200",
  "Seasonal Spike": "bg-sky-50 text-sky-700 ring-sky-200",
  "Exited Zone": "bg-slate-100 text-slate-600 ring-slate-200",
  "RELEX Gap": "bg-orange-50 text-orange-700 ring-orange-200",
  Other: "bg-slate-100 text-slate-500 ring-slate-200",
}

export default function RootCauseBadge({ rootCause }: Props) {
  const classes = STYLES[rootCause] ?? STYLES.Other
  return (
    <span className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${classes}`}>
      {rootCause}
    </span>
  )
}

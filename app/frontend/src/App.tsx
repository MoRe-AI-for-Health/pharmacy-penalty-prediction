import { useState } from "react"
import Home from "./pages/Home"
import PredictOrders from "./pages/PredictOrders"
import AnalyseInvoices from "./pages/AnalyseInvoices"

type Page = "home" | "predict" | "analyse"

export default function App() {
  const [page, setPage] = useState<Page>("home")

  if (page === "predict") return <PredictOrders onHome={() => setPage("home")} />
  if (page === "analyse") return <AnalyseInvoices onHome={() => setPage("home")} />
  return <Home onSelect={setPage} />
}

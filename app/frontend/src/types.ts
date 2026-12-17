export type BBStatus = "PASS" | "FAIL" | "UNKNOWN" | "ID_UNVERIFIED"
export type SelectionReason = "chronic_override" | "risk_score"
export type Decision = "accept_suggestion" | "keep_original" | "custom"

export interface ReviewRow {
  rank: number
  ProductName: string
  current_supplier: string | null
  risk_pct: number
  root_cause: string
  times_penalized: number
  last_penalized: string | null
  bb_status_now: BBStatus
  current_bpack: number | null
  current_pack_price: number | null
  OrderedQty: number
  suggested_qty: number | null
  penalty_sek: number | null
  selection_reason: SelectionReason
  ProductID_std: string
  PharmacyID: string
  OrderDate: string
  batch_week: string
}

export interface ReviewTableResponse {
  week_start: string
  week_end: string
  count: number
  rows: ReviewRow[]
}

export interface DecisionPayload {
  batch_week: string
  product_id: string
  decision: Decision
  pharmacy_id?: string | null
  product_name?: string | null
  order_date?: string | null
  risk_pct?: number | null
  root_cause?: string | null
  ordered_qty?: number | null
  suggested_qty?: number | null
  final_qty?: number | null
  notes?: string | null
}

# Retail Intelligence AI System — End-to-End Execution & Demo Report

## Task 1 — Data Cleaning & Sales Overview
- **Orders cleaned:** 5,015 raw → 15 exact duplicates removed → **5,000** unique orders (2026-01-01 to 2026-06-30).
- **Order statuses:** {'Completed': 4505, 'Returned': 285, 'Cancelled': 210}
- **Missing values:** 0 in orders, 0 in reviews.
- **Completed gross revenue:** PKR 107,295,600
- **Discounts applied (completed):** PKR 10,787,240 (avg 9.88%)
- **Completed net revenue (after discounts):** **PKR 96,508,360** across 4,505 completed orders (13,422 units).
- **All-orders net order value (incl. returned/cancelled):** PKR 107,427,190
- **Return rate:** 5.7% | **Cancellation rate:** 4.2%

### Product Performance & Defect Rates
| Product | Category | Units Sold | Net Revenue (PKR) | Reviews | Defect Count | Defect Rate (% of Reviews) | Return Rate (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Cooler | Cooling | 1,163 | 24,508,150 | 99 | 14 | 14.1% | 8.0% |
| Air Fryer | Kitchen | 1,096 | 16,989,300 | 88 | 12 | 13.6% | 5.3% |
| Headphones | Audio | 1,120 | 8,948,950 | 118 | 22 | 18.6% | 5.1% |
| Fan | Cooling | 1,109 | 8,521,250 | 105 | 7 | 6.7% | 7.6% |
| Webcam | Office | 1,124 | 7,394,535 | 79 | 8 | 10.1% | 4.2% |
| Blender | Kitchen | 1,070 | 6,166,080 | 103 | 13 | 12.6% | 7.7% |
| Speaker | Audio | 1,098 | 5,486,320 | 91 | 14 | 15.4% | 5.3% |
| Keyboard | Office | 1,172 | 5,063,280 | 93 | 11 | 11.8% | 3.7% |
| Kettle | Kitchen | 1,131 | 4,165,805 | 109 | 13 | 11.9% | 6.0% |
| Earbuds | Audio | 1,154 | 3,864,095 | 112 | 37 | 33.0% | 6.2% |
| Lamp | Office | 1,066 | 3,078,400 | 106 | 13 | 12.3% | 4.8% |
| Mouse | Office | 1,119 | 2,322,195 | 97 | 20 | 20.6% | 4.5% |

## Task 2 — Vector Database Summary
- **Total indexed chunks:** 15
- **Vocabulary size:** 114 normalized terms
- **Embedding store:** `outputs/vector_db/embeddings.npz` + `outputs/vector_db/metadata.json`

## Task 3 — Multi-Agent Live Demo Transcript (All 6 Example Queries)

### Q1: Which product generated the highest revenue?
**Delegated Agents:** Data Analyst Agent

The product with the highest net revenue (after discounts, Completed orders) is **Cooler** (Cooling) generating **PKR 24,508,150** across 1,163 units (374 completed orders; gross PKR 27,330,500, discounts PKR 2,822,350).
Top 3 products by net revenue: Cooler (PKR 24,508,150), Air Fryer (PKR 16,989,300), Headphones (PKR 8,948,950).

### Q2: Which product received the most defect complaints?
**Delegated Agents:** Classification Agent

Most defect complaints (by count): **Earbuds** (37 complaints, 33.0% of its reviews, return rate 6.2%). Highest defect complaint rate (% of reviews): **Earbuds** (33.0%, 37/112 reviews).
- Top 3 by defect count: Earbuds (37 defects, 33.0% of reviews), Headphones (22 defects, 18.6% of reviews), Mouse (20 defects, 20.6% of reviews)
- Top 3 by defect rate: Earbuds (33.0%, 37/112 reviews), Mouse (20.6%, 20/97 reviews), Headphones (18.6%, 22/118 reviews)
- Overall review breakdown (n=1,200): Positive Feedback: 639 (53.2%), Delivery: 190 (15.8%), Product Defect: 184 (15.3%), Billing: 102 (8.5%), Order Fulfillment: 85 (7.1%)

### Q3: What is the company's refund policy?
**Delegated Agents:** Knowledge Agent

- Approved refunds take 5-7 business days. [Billing_Policy.txt | Billing_Policy.txt#chunk_1]
- Refunds are issued through the original payment method. [Billing_Policy.txt | Billing_Policy.txt#chunk_3]

**Citations:** Billing_Policy.txt (Billing_Policy.txt#chunk_1, score=0.56); Billing_Policy.txt (Billing_Policy.txt#chunk_3, score=0.55)

### Q4: Which products should management investigate first?
**Delegated Agents:** Data Analyst Agent, Classification Agent, Recommendation Agent

Management should investigate these products first (ranked by combined defect rate, defect count, and revenue at risk):
1. **Earbuds** (Audio) — priority score 0.789 | 37 defect complaints (33.0% of reviews), return rate 6.2%, net revenue PKR 3,864,095.
2. **Cooler** (Cooling) — priority score 0.554 | 14 defect complaints (14.1% of reviews), return rate 8.0%, net revenue PKR 24,508,150.
3. **Headphones** (Audio) — priority score 0.525 | 22 defect complaints (18.6% of reviews), return rate 5.1%, net revenue PKR 8,948,950.

Recommended action: Run QA batch audits on these SKUs first, because manufacturing defects reported within 7 days qualify for free replacement under Warranty_Policy.txt.


**Supporting Sales Context:**
Completed net revenue: **PKR 96,508,360** (4,505 orders, return rate 5.7%, cancel rate 4.2%). Highest-revenue product: **Cooler** (PKR 24,508,150, 1,163 units).


**Supporting Complaint Data:**
Most defect complaints (by count): **Earbuds** (37 complaints, 33.0% of its reviews, return rate 6.2%). Highest defect complaint rate (% of reviews): **Earbuds** (33.0%, 37/112 reviews).
- Top 3 by defect count: Earbuds (37 defects, 33.0% of reviews), Headphones (22 defects, 18.6% of reviews), Mouse (20 defects, 20.6% of reviews)
- Top 3 by defect rate: Earbuds (33.0%, 37/112 reviews), Mouse (20.6%, 20/97 reviews), Headphones (18.6%, 22/118 reviews)
- Overall review breakdown (n=1,200): Positive Feedback: 639 (53.2%), Delivery: 190 (15.8%), Product Defect: 184 (15.3%), Billing: 102 (8.5%), Order Fulfillment: 85 (7.1%)

### Q5: Can a customer replace defective earbuds after five days?
**Delegated Agents:** Knowledge Agent

Yes — a customer can **replace defective earbuds reported within 5 days** of delivery, provided it is a confirmed manufacturing defect (not accidental damage). While opened earbuds cannot be returned for a change of mind, defective items are covered under the warranty policy, which grants replacement for defects reported within 7 days of delivery. Note that Audio products (including Earbuds) carry a 6-month warranty overall.

**Citations:** Warranty_Policy.txt (Warranty_Policy.txt#chunk_1, score=0.48); Warranty_Policy.txt (Warranty_Policy.txt#chunk_2, score=0.39); Return_Policy.txt (Return_Policy.txt#chunk_2, score=0.33)

### Q6: Analyze customer complaints and recommend improvements based on company policies.
**Delegated Agents:** Classification Agent, Knowledge Agent, Recommendation Agent

1. **Quality Assurance & Warranty Triage (184 defect complaints):** Prioritize batch inspection for **Earbuds, Cooler, Headphones**. Under `Warranty_Policy.txt`, confirmed manufacturing defects reported within 7 days require free replacement (repair thereafter within the 6-month Audio / 12-month standard warranty per `Product_Catalog.txt`), directly driving replacement cost and return risk.
2. **Courier & Delivery SLA Enforcement (190 delivery complaints):** Escalate delayed shipments and tracking gaps to courier partners immediately per `Delivery_Policy.txt` (SLAs: 2–4 business days for Karachi/Lahore; 3–6 business days for Islamabad/Multan/Peshawar).
3. **Billing Reconciliation & Refund Speed (102 billing complaints):** Automate duplicate-charge detection using dual transaction references and track refund turnaround against the 5–7 business day commitment in `Billing_Policy.txt` (refunds via original payment method).
4. **Warehouse Packing Verification (85 fulfillment complaints):** Add barcode/photo verification before dispatch to prevent wrong items, missing accessories, or empty boxes; standardize the 48-hour reporting intake (order ID + photos) per `Order_Fulfillment.txt`.


**Supporting Complaint Data:**
Most defect complaints (by count): **Earbuds** (37 complaints, 33.0% of its reviews, return rate 6.2%). Highest defect complaint rate (% of reviews): **Earbuds** (33.0%, 37/112 reviews).
- Top 3 by defect count: Earbuds (37 defects, 33.0% of reviews), Headphones (22 defects, 18.6% of reviews), Mouse (20 defects, 20.6% of reviews)
- Top 3 by defect rate: Earbuds (33.0%, 37/112 reviews), Mouse (20.6%, 20/97 reviews), Headphones (18.6%, 22/118 reviews)
- Overall review breakdown (n=1,200): Positive Feedback: 639 (53.2%), Delivery: 190 (15.8%), Product Defect: 184 (15.3%), Billing: 102 (8.5%), Order Fulfillment: 85 (7.1%)

### Insufficient-Information Test (RAG Abstention Guard)
**Query:** What is the company's international customs and air-freight tariff policy for exports to Europe?
**Delegated Agents:** Knowledge Agent

Insufficient supporting information in the provided company knowledge base to answer this question reliably. Please consult management or expand the policy documents.

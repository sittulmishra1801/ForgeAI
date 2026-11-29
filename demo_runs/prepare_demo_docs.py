"""Generate realistic multi-document corpora for the two mandatory ForgeAI demonstrations."""

from __future__ import annotations

from pathlib import Path
from typing import List

import fitz


def _write_pdf(path: Path, pages: List[str]) -> None:
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((54, 60), page_text, fontsize=10.5)
    doc.save(str(path))
    doc.close()


def prepare_demo_corpora(base_dir: Path = Path("demo_runs")) -> dict:
    # ------------------------------------------------------------------
    # Demo 1: HR Policy Assistant (PDFs)
    # ------------------------------------------------------------------
    hr_dir = base_dir / "demo_1_hr_policy" / "source_docs"
    hr_dir.mkdir(parents=True, exist_ok=True)

    _write_pdf(
        hr_dir / "oceanai_leave_policy_2026.pdf",
        [
            (
                "OCEANAI TECHNOLOGIES - LEAVE & TIME-OFF POLICY (EFFECTIVE JAN 1, 2026)\n\n"
                "1. Annual Earned Leave (EL): Full-time employees accrue 20 working days of Annual Leave per "
                "calendar year (1.67 days/month). Probationary employees (first 90 days) may take up to 3 days "
                "from accrued leave with manager approval.\n"
                "2. Carryover Rule: A maximum of 5 unused Annual Leave days may be carried over into Q1 "
                "(January 1 - March 31) of the following year. Any excess unused days expire on April 1.\n"
                "3. Sick & Wellness Leave: Employees receive 10 paid Sick Leave days annually. Medical "
                "documentation from a licensed practitioner is required for absences exceeding 3 consecutive days.\n"
                "4. Public Holidays: OceanAI observes 11 designated national and company holidays annually."
            ),
            (
                "5. Parental & Family Leave:\n"
                "- Primary Caregiver / Maternity Leave: 18 weeks at 100% base salary for employees with at least 6 months of tenure.\n"
                "- Secondary Caregiver / Paternity Leave: 4 weeks paid within 6 months of birth or adoption.\n"
                "- Bereavement Leave: Up to 5 paid days for immediate family members.\n\n"
                "6. Leave Application SLA: Planned leave of 3+ days must be submitted in the HRIS portal at least "
                "10 business days in advance. Emergency sick leave must be logged before 10:00 AM local time."
            ),
        ],
    )

    _write_pdf(
        hr_dir / "oceanai_benefits_and_conduct.pdf",
        [
            (
                "OCEANAI TECHNOLOGIES - EMPLOYEE BENEFITS & WORKPLACE RULES\n\n"
                "1. Health & Dental Insurance: OceanAI covers 100% of employee premiums and 75% of dependent "
                "premiums under the Gold PPO plan effective from the first day of the month following hire.\n"
                "2. Remote & Hybrid Work Policy: Engineering and product teams operate on a 3-day in-office "
                "hybrid schedule (Tuesday, Wednesday, Thursday). Employees receive a $600 annual home-office "
                "equipment stipend, reimbursed against valid receipts.\n"
                "3. Learning & Certification Budget: Each full-time employee has an annual $1,500 L&D allowance "
                "for conferences, courses, and cloud/AI certifications with prior manager sign-off."
            ),
            (
                "4. Expense Reimbursement & Travel:\n"
                "- Meal per diem during business travel is capped at $65/day.\n"
                "- Expense reports must be submitted within 30 calendar days of travel completion.\n\n"
                "5. Code of Conduct & Confidentiality:\n"
                "- Employees must protect proprietary source code and customer datasets.\n"
                "- External speaking engagements require approval from Legal and Communications 14 days prior.\n"
                "- Note: Individual salary bands, equity vesting schedules, and performance bonus formulas are "
                "not published in this handbook; employees should consult their Offer Letter or People Partner."
            ),
        ],
    )

    # ------------------------------------------------------------------
    # Demo 2: Spare Parts Procurement Assistant (Product CSV + Supplier PDFs)
    # ------------------------------------------------------------------
    parts_dir = base_dir / "demo_2_spare_parts" / "source_docs"
    parts_dir.mkdir(parents=True, exist_ok=True)

    (parts_dir / "spare_parts_catalog.csv").write_text(
        "part_id,part_name,category,supplier_id,unit_price_usd,stock_qty,reorder_point,lead_time_days,warranty_months,spec_summary\n"
        "SP-101,Precision Ball Bearing 6205-2RS,Bearings,SUP-APEX,24.50,140,40,5,24,25x52x15mm sealed chrome steel rated to 12000 RPM\n"
        "SP-104,High-Pressure Hydraulic Valve HV-200,Hydraulics,SUP-APEX,145.00,18,15,7,18,Max 350 bar operating pressure 3/4-inch NPT port\n"
        "SP-208,Brushless Servo Motor 750W,Actuators,SUP-VORTEX,420.00,6,10,14,36,48V DC 2.4 Nm torque with incremental 2500 PPR encoder\n"
        "SP-312,PTFE Chemical Gasket Kit,Seals,SUP-MERIDIAN,18.75,260,50,3,12,Temp range -60C to +260C chemical resistant pack of 10\n"
        "SP-415,Industrial Proximity Sensor M18,Sensors,SUP-VORTEX,64.00,0,20,10,24,Inductive PNP NO 8mm sensing distance IP67 rated\n"
        "SP-520,Variable Frequency Drive 3.7kW,Electronics,SUP-MERIDIAN,510.00,9,5,12,24,3-phase 380-480V input Modbus RTU built-in\n"
        "SP-603,Reinforced Timing Belt HTD-8M,Transmission,SUP-APEX,39.00,45,20,4,12,1200mm pitch length 30mm width fiberglass cord\n",
        encoding="utf-8",
    )

    _write_pdf(
        parts_dir / "supplier_terms_and_slas.pdf",
        [
            (
                "PROCUREMENT SUPPLIER DIRECTORY & SLA HANDBOOK\n\n"
                "Supplier ID: SUP-APEX | Name: Apex Industrial Components Ltd.\n"
                "- Primary Categories: Bearings, Hydraulics, Transmission.\n"
                "- Payment Terms: Net 30 days. Minimum Order Quantity (MOQ): $250 per purchase order.\n"
                "- Volume Discount: 8% discount on orders of 50+ units of any single SKU.\n"
                "- Expedited Air Freight: Available for $85 flat fee, reducing lead time by 2 business days.\n\n"
                "Supplier ID: SUP-VORTEX | Name: Vortex Motion & Sensing Inc.\n"
                "- Primary Categories: Actuators, Sensors.\n"
                "- Payment Terms: Net 45 days. Minimum Order Quantity (MOQ): 2 units for Actuators, 10 units for Sensors.\n"
                "- Backorder Policy: Out-of-stock items (e.g., stock_qty = 0) incur standard lead_time_days plus 3 days staging."
            ),
            (
                "Supplier ID: SUP-MERIDIAN | Name: Meridian Flow & Controls Corp.\n"
                "- Primary Categories: Seals, Electronics.\n"
                "- Payment Terms: Net 30 days. Free ground shipping on orders >= $500; otherwise $35 shipping fee.\n"
                "- Return Policy: Unused sealed parts may be returned within 21 days subject to a 10% restocking fee.\n\n"
                "Procurement Approval Thresholds:\n"
                "- Orders <= $1,000: Auto-approved by Plant Supervisor.\n"
                "- Orders $1,001 - $10,000: Require Procurement Manager sign-off.\n"
                "- Orders > $10,000: Require Finance Director dual approval.\n"
                "- Note: Competitor pricing, unapproved vendor substitutions, and custom OEM tooling quotes are out of scope."
            ),
        ],
    )

    return {"hr_dir": str(hr_dir), "parts_dir": str(parts_dir)}


if __name__ == "__main__":
    out = prepare_demo_corpora()
    print("Prepared demo corpora:", out)


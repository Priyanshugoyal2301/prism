#!/usr/bin/env python3
"""Deterministic generator for the expanded knowledge-base corpus.

Produces data/corpus/knowledge_base.json: ~200 synthetic company
knowledge-base documents across HR, IT, finance, travel-adjacent,
product support, facilities, security, engineering and sales/CS.

Stdlib only, no network, fixed seed: re-running produces byte-identical
output. Each document is assembled from a hand-written topic catalogue
(title, focus phrase, concrete rule with real thresholds) combined with
per-domain sentence pools, so documents share a house style without
repeating identical bodies.

Deliberately avoids the vocabulary of the 18 hand-written demo documents
(Doc_01..Doc_05 bench scenarios: workshop / Pune / cancellation /
catering / reimbursement / international travel), so the expanded corpus
does not outrank them on their own queries. A guard at the end asserts
those terms never appear in a generated body.

Usage:  python scripts/generate_corpus.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SEED = 20261224
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "corpus" / "knowledge_base.json"

# Terms owned by the hand-written demo corpus; generated bodies must not
# contain them (protects bench-scenario ranking).
BANNED = ["workshop", "pune", "cancellation", "catering", "reimbursement",
          "international", "booking", "business trip"]

# ---------------------------------------------------------------------------
# Topic catalogue: (title, focus phrase, concrete rule)
# The rule carries the specific numbers/thresholds that make a document
# retrievable and citable; focus is the noun phrase woven through the body.
# ---------------------------------------------------------------------------

HR_TOPICS = [
    ("Earned Leave Accrual and Carry-Forward", "earned leave accrual", "1.67 days credited on the first of each month, with carry-forward capped at 45 days"),
    ("Casual Leave and Sick Leave Rules", "casual and sick leave", "12 casual days and 10 sick days a year, with a medical certificate required beyond 2 consecutive sick days"),
    ("Maternity and Paternity Leave", "maternity and paternity leave", "26 weeks of paid maternity leave and 15 working days of paternity leave to be taken within 6 months of the birth"),
    ("Bereavement and Compassionate Leave", "bereavement leave", "5 working days for an immediate family member, extendable by 5 more days with HR approval"),
    ("Payroll Calendar and Payslip Access", "the payroll calendar", "salary credited on the last working day of the month, with payslips published by the 3rd of the following month"),
    ("Provident Fund Contributions and UAN", "provident fund contributions", "12 percent of basic pay from both employee and employer, with the UAN activated within 7 days of joining"),
    ("ESI Coverage and Eligibility", "ESI coverage", "coverage for employees earning up to Rs 21,000 a month, with the e-Pehchan card issued within 10 days"),
    ("Gratuity Eligibility and Calculation", "gratuity", "eligibility after 5 years of continuous service, calculated at 15 days of last-drawn wages per completed year"),
    ("Annual Appraisal Cycle and Ratings", "the annual appraisal cycle", "self-reviews due by 15 January, calibration through February, and rating letters released by 20 March"),
    ("Mid-Year Performance Check-In", "the mid-year check-in", "a documented 45-minute review in July covering goal progress, with no rating assigned at mid-year"),
    ("Performance Improvement Plans", "performance improvement plans", "a 60-day plan with weekly check-ins and written success criteria agreed in the first week"),
    ("POSH Policy and Internal Committee", "POSH complaints", "written complaints accepted within 3 months of an incident, with the inquiry completed within 90 days"),
    ("Employee Referral Bonus Scheme", "the referral bonus", "Rs 25,000 for engineering hires and Rs 10,000 for other roles, paid after the referee completes 90 days"),
    ("Internal Job Postings and Transfers", "internal transfers", "eligibility after 18 months in the current role, with a maximum of 2 active applications at a time"),
    ("Notice Period and Exit Formalities", "notice period and exit formalities", "60 days of notice for most roles and 90 days for leadership, with asset return due 2 days before the last day"),
    ("Full and Final Settlement Timelines", "full and final settlement", "settlement processed within 45 days of the last working day, with Form 16 issued by 15 June"),
    ("Probation Period and Confirmation", "probation and confirmation", "a 6-month probation, extendable once by up to 3 months with documented feedback shared in advance"),
    ("Work From Home and Hybrid Attendance", "hybrid attendance", "3 days a week in office for hybrid roles, with attendance regularisation allowed twice a month"),
    ("Overtime and Compensatory Off", "overtime and compensatory off", "comp-off credited for weekend work beyond 4 hours and usable within 60 days of earning it"),
    ("Learning and Development Budget", "the learning budget", "Rs 40,000 a year per employee for courses and certifications, approved by the manager in advance"),
    ("Group Health Insurance and Dependants", "group health insurance", "Rs 5 lakh base cover for the employee, with parents addable at a subsidised premium during the April enrolment window"),
    ("Code of Conduct and Disciplinary Process", "the code of conduct", "written warnings kept on record for 12 months, with a hearing offered within 5 working days of a charge sheet"),
    ("Background Verification for New Hires", "background verification", "checks covering education, prior employment and address, typically closed within 10 working days"),
    ("Offer Letters and Joining Documents", "joining documentation", "signed offer acceptance within 5 days and original documents verified on the first day of joining"),
    ("Shift Allowances and Night-Shift Rules", "shift allowances", "Rs 400 per night shift worked between 10 pm and 6 am, paid with the following month's salary"),
    ("Employee Stock Options and Vesting", "employee stock options", "4-year vesting with a 1-year cliff, and a 90-day exercise window after exit"),
    ("Relocation Assistance for New Joiners", "relocation assistance", "a one-time Rs 75,000 allowance for moves above 300 km, claimed within 90 days of joining"),
    ("Grievance Redressal Process", "employee grievances", "acknowledgement within 2 working days and a reasoned written response within 15 working days"),
]

IT_TOPICS = [
    ("VPN Access Setup and Troubleshooting", "VPN access", "split-tunnel access with MFA push approval, sessions capped at 12 hours before re-authentication"),
    ("Laptop Issue, Refresh and Replacement", "laptop refresh", "a 4-year refresh cycle, with accidental-damage cover for 1 incident per device"),
    ("Password Policy and Account Lockout", "password rules", "a 14-character minimum, rotation every 180 days, and lockout after 5 failed attempts for 30 minutes"),
    ("Software Request and Licence Approval", "software requests", "standard catalogue titles approved within 1 working day, non-catalogue requests reviewed every Tuesday"),
    ("IT Incident Priority and SLA Matrix", "incident priorities", "P1 response in 15 minutes with a 4-hour resolution target, P2 response within 1 hour"),
    ("Email Quota and Mailbox Archiving", "mailbox quotas", "a 50 GB mailbox with auto-archiving of mail older than 2 years"),
    ("Multi-Factor Authentication Enrolment", "MFA enrolment", "authenticator-app enrolment within 24 hours of account creation, hardware keys mandatory for admin accounts"),
    ("Wi-Fi and Guest Network Access", "office Wi-Fi", "WPA3-Enterprise on the staff network and guest vouchers valid for 24 hours"),
    ("Printer Setup and Secure Release", "secure printing", "badge-release printing with jobs held for 4 hours before automatic deletion"),
    ("Mobile Device Management for BYOD", "BYOD enrolment", "a managed work profile with remote wipe limited to company data only"),
    ("New Joiner IT Onboarding Checklist", "IT onboarding", "laptop, accounts and access ready by 9 am on day one when the request lands 3 days ahead"),
    ("Access Requests for Internal Tools", "tool access requests", "manager approval plus data-owner approval for systems holding customer records, recertified quarterly"),
    ("Video Conferencing Room Support", "meeting-room AV support", "a 10-minute response for rooms flagged executive, with spare clickers kept in every room"),
    ("Data Backup and File Recovery", "file recovery", "version history kept for 90 days and full restores completed within 1 working day"),
    ("Operating System Patching Windows", "OS patching", "security patches pushed within 7 days of release, with 2 deferrals allowed before enforcement"),
    ("Antivirus and Endpoint Protection Alerts", "endpoint protection alerts", "quarantined files reviewed by the security desk within 4 working hours"),
    ("Shared Mailboxes and Distribution Lists", "shared mailboxes", "ownership reviewed every 6 months, lists with no traffic for 180 days retired after notice"),
    ("Remote Desktop and Virtual Desktops", "virtual desktops", "4 vCPU and 16 GB RAM as the standard profile, sessions idle for 2 hours disconnected automatically"),
    ("IT Asset Tagging and Inventory Audits", "asset inventory", "barcode audits twice a year, with discrepancies explained within 5 working days"),
    ("Helpdesk Hours and Escalation Path", "helpdesk escalation", "support from 8 am to 8 pm on working days, escalation to the duty manager after 2 missed updates"),
    ("Browser and Extension Allowlist", "browser extensions", "an allowlist reviewed monthly, unlisted extensions blocked by policy within 24 hours"),
    ("Cloud Storage Quotas and Sharing Links", "cloud storage sharing", "1 TB per employee, external sharing links expiring after 30 days by default"),
    ("Developer Workstation Standards", "developer workstations", "32 GB RAM and a 1 TB SSD as standard, admin rights granted through just-in-time elevation"),
    ("Deprovisioning Access on Exit", "access deprovisioning", "accounts disabled within 4 hours of the confirmed last working day"),
]

FIN_TOPICS = [
    ("Vendor Invoice Submission Requirements", "vendor invoices", "GSTIN, PO number and bank details mandatory on every invoice, dated within the same financial quarter"),
    ("Vendor Payment Cycle and Terms", "vendor payment terms", "net-30 as standard, net-45 for contracts above Rs 25 lakh unless negotiated otherwise"),
    ("Purchase Orders and Three-Way Match", "three-way matching", "PO, goods receipt and invoice matched within a 2 percent tolerance before payment is released"),
    ("Budget Planning and Quarterly Forecasts", "quarterly forecasts", "department forecasts locked by the 10th of the quarter's first month, variance above 5 percent explained in writing"),
    ("TDS Deduction Rates and Certificates", "TDS deduction", "10 percent on professional fees under section 194J, certificates issued quarterly on Form 16A"),
    ("GST Input Credit Reconciliation", "GST input credit", "vendor filings reconciled against GSTR-2B by the 20th of each month"),
    ("Procurement Thresholds and Approvals", "procurement thresholds", "3 quotes required above Rs 1 lakh and a competitive tender above Rs 10 lakh"),
    ("Petty Cash and Imprest Accounts", "petty cash", "a Rs 20,000 float per office, replenished when the balance falls below Rs 5,000"),
    ("Corporate Credit Card Usage Rules", "corporate cards", "a Rs 2 lakh monthly limit for managers, statements reconciled by the 7th of each month"),
    ("Capital Expenditure Approval Process", "capital expenditure", "capex above Rs 5 lakh routed to the finance committee, which meets on alternate Thursdays"),
    ("Month-End Close Calendar", "the month-end close", "journals posted by working day 3 and management accounts published by working day 7"),
    ("Payroll Tax Declarations and Proofs", "tax declarations", "investment proofs due by 15 January, with the tax regime selection locked for the financial year"),
    ("Vendor Onboarding and Bank Verification", "vendor onboarding", "cancelled-cheque verification and a callback check completed before the first payment is released"),
    ("Contract Renewal and Price Escalation", "contract renewals", "renewal reviews starting 90 days before expiry, price escalation capped at CPI plus 2 percent"),
    ("Audit Requests and Evidence Handling", "audit evidence", "evidence shared through the audit portal within 3 working days of a request"),
    ("Foreign Currency Payments and FEMA Forms", "outward remittances", "Form A2 with a valid purpose code mandatory, bank charges allocated as the contract specifies"),
    ("Fixed Asset Register and Depreciation", "fixed assets", "assets above Rs 10,000 capitalised, laptops depreciated over 3 years on a straight-line basis"),
    ("Customer Billing and Credit Notes", "credit notes", "credit notes approved by the account owner and issued within 5 working days of agreement"),
    ("Bad Debt Provisioning Policy", "bad debt provisioning", "a 25 percent provision at 90 days overdue and 100 percent beyond 180 days"),
    ("Department Cost Centres and Coding", "cost-centre coding", "every invoice coded to a cost centre and project code before approval routing begins"),
    ("Advance Payments to Suppliers", "supplier advances", "advances capped at 30 percent of contract value, a bank guarantee required above Rs 5 lakh"),
    ("Insurance Claims for Company Assets", "asset insurance claims", "incidents reported within 48 hours, surveyor visits arranged within 3 working days"),
    ("Treasury and Bank Account Mandates", "bank mandates", "dual authorisation for payments above Rs 10 lakh, mandates reviewed every April"),
    ("Financial Delegation of Authority", "delegation of authority", "spending authority tiered at Rs 50,000, Rs 2 lakh and Rs 10 lakh by management level"),
]

TRV_TOPICS = [
    ("Visa Support Letters for Employees", "visa support letters", "letters issued within 3 working days, stating role, tenure and approved leave dates"),
    ("Forex Card Issue and Loading", "forex cards", "cards loaded up to the approved per-diem total and issued 2 working days before departure"),
    ("Cab Policy for Airport Transfers", "airport cab transfers", "sedan category as standard, with a Rs 1,800 cap per airport trip in metro cities"),
    ("Hotel Rate Caps by City Tier", "hotel rate caps", "Rs 6,500 a night in tier-1 cities and Rs 4,500 elsewhere, taxes included"),
    ("Per-Diem Allowances for Domestic Trips", "per-diem allowances", "Rs 2,000 a day for meals and incidentals in tier-1 cities, Rs 1,500 elsewhere"),
    ("Travel Insurance Cover and Assistance", "travel insurance", "medical cover of USD 100,000 with a 24x7 assistance helpline printed on the policy card"),
    ("Passport Renewal Support", "passport renewal support", "tatkaal appointments facilitated for urgent client visits, fees settled through payroll"),
    ("Rail and Flight Class Entitlements", "flight class entitlements", "premium economy above 6 hours of flying time, business class only with CXO approval"),
    ("Ground Transport and Mileage Rates", "mileage rates", "Rs 12 per kilometre for personal cars, tolls settled against FASTag statements"),
    ("Travel Desk Service Hours", "the travel desk", "support from 7 am to 11 pm IST, emergency changes handled on the duty phone overnight"),
    ("Group Travel for Conferences", "conference group travel", "block reservations for groups above 10, rooming lists frozen 7 days before check-in"),
    ("Luggage Allowance and Excess Baggage", "excess baggage", "15 kg above the airline allowance covered when carrying demo equipment"),
    ("SIM Cards and Roaming for Overseas Trips", "overseas roaming", "a roaming pack activated 1 day before departure, data capped at 5 GB per week"),
    ("Travel Approval Workflow and Lead Times", "travel approvals", "requests raised 10 working days ahead for overseas trips and 5 days for domestic ones"),
]

SUP_TOPICS = [
    ("API Rate Limits and Quotas", "API rate limits", "600 requests a minute per API key on the standard plan, with a burst allowance of 100"),
    ("Single Sign-On with SAML and OIDC", "SSO configuration", "SAML 2.0 and OIDC supported, metadata exchange typically completed within 2 working days"),
    ("Data Export Formats and Scheduling", "data exports", "CSV and JSON exports up to 5 GB, scheduled exports delivered by 6 am UTC"),
    ("Uptime SLA and Service Credits", "the uptime SLA", "99.9 percent monthly uptime, service credits starting at 10 percent below target"),
    ("Customer Onboarding Checklist", "customer onboarding", "a 30-60-90 day plan with data migration in week 2 and admin training in week 4"),
    ("Webhook Delivery and Retries", "webhook retries", "exponential backoff over 24 hours, endpoints disabled after 50 consecutive failures"),
    ("User Roles and Permission Sets", "permission sets", "4 built-in roles plus custom sets, admin actions logged for 400 days"),
    ("Audit Log Retention and Access", "audit log retention", "logs retained for 400 days on standard plans and 7 years on enterprise plans"),
    ("Backup and Disaster Recovery Objectives", "disaster recovery", "an RPO of 15 minutes and an RTO of 4 hours, tested twice a year"),
    ("Supported Browsers and Mobile Apps", "supported browsers", "the last 2 versions of Chrome, Edge, Firefox and Safari, and iOS 16 and above"),
    ("Integration with Salesforce and HubSpot", "CRM integrations", "bidirectional sync every 15 minutes, field mapping reviewed during onboarding"),
    ("API Authentication and Key Rotation", "API key rotation", "keys rotatable without downtime, old keys valid for a 7-day overlap window"),
    ("Sandbox Environments and Test Data", "sandbox environments", "sandboxes refreshed monthly with masked production-like data, capped at 10 GB"),
    ("Support Ticket Priorities and Response Times", "support response times", "first response in 1 hour for urgent tickets on premium plans, 8 hours on standard"),
    ("Status Page and Incident Communication", "incident communication", "status updates every 30 minutes during a major incident, postmortem published within 5 days"),
    ("Data Residency and Regional Hosting", "data residency", "hosting regions in Mumbai, Singapore and Frankfurt, the region fixed at provisioning"),
    ("Custom Domains and SSL Certificates", "custom domains", "certificates auto-renewed 30 days before expiry, DNS validation through a CNAME record"),
    ("Bulk Import and Data Migration Tools", "bulk imports", "CSV imports up to 100,000 rows per file, validation report returned within 10 minutes"),
    ("Notification Preferences and Email Digests", "notification digests", "daily digests sent at 8 am local time, critical alerts always delivered immediately"),
    ("Accessibility Conformance and VPAT", "accessibility conformance", "WCAG 2.1 AA as the target, the VPAT refreshed every 12 months"),
    ("Product Release Notes and Deprecation Policy", "API deprecations", "6 months of notice before an endpoint is retired, sunset headers sent from day one"),
    ("Usage Analytics and Adoption Reports", "usage analytics", "weekly active users and feature adoption refreshed every Monday by 9 am"),
    ("Two-Factor Authentication for Customers", "customer two-factor authentication", "TOTP and hardware keys supported, recovery codes issued in sets of 10"),
    ("File Attachment Limits and Virus Scanning", "attachment limits", "25 MB per file, every upload scanned before it becomes downloadable"),
    ("Search Indexing and Result Freshness", "search freshness", "new records searchable within 60 seconds, a full reindex available on enterprise plans"),
    ("Trial Extensions and Plan Upgrades", "trial extensions", "a 14-day trial extendable once by 7 days with account-team approval"),
]

FAC_TOPICS = [
    ("Meeting Room Reservation Etiquette", "meeting room reservations", "rooms released after 10 minutes of no-show, recurring reservations capped at 8 weeks"),
    ("Desk Allocation and Hot-Desking", "hot-desking", "desks reserved through the workplace app, lockers cleared every Friday evening"),
    ("Office Access Cards and Visitor Passes", "visitor passes", "visitors registered 1 day ahead, passes valid for the calendar day only"),
    ("Cafeteria Timings and Meal Subsidies", "cafeteria subsidies", "lunch served from 12:30 to 2:30 pm, subsidised meals priced at Rs 60 for employees"),
    ("Parking Allocation and EV Charging", "parking allocation", "basement slots allotted by seniority band, EV chargers limited to 4 hours per session"),
    ("Housekeeping and Washroom Complaints", "housekeeping requests", "washroom issues attended within 30 minutes during office hours"),
    ("Air Conditioning and Temperature Settings", "office temperature", "set points maintained between 23 and 25 degrees, changes requested through facilities"),
    ("Courier and Mailroom Services", "courier services", "outbound parcels collected at 4 pm, same-city delivery targeted for the next working day"),
    ("Office Relocation and Seat Moves", "seat moves", "moves scheduled on weekends, crates delivered 3 days before the move"),
    ("Fire Drills and Evacuation Wardens", "fire drills", "drills every 6 months, floor wardens identified by orange armbands"),
    ("First Aid Rooms and Medical Emergencies", "first aid rooms", "a trained nurse on site from 9 am to 6 pm, an ambulance tie-up within 15 minutes"),
    ("Ergonomic Furniture Requests", "ergonomic furniture", "sit-stand desks prioritised on medical advice, delivery within 10 working days"),
    ("Pantry Supplies and Coffee Machines", "pantry supplies", "machines serviced weekly, consumables restocked twice a day"),
    ("Waste Segregation and Recycling", "waste segregation", "4-stream bins on every floor, e-waste collected on the last Friday of the month"),
    ("Building Maintenance Shutdowns", "maintenance shutdowns", "planned shutdowns announced 7 days ahead, usually on the second Sunday of the month"),
    ("Lost and Found Process", "lost and found", "items logged at reception and held for 30 days before donation or disposal"),
    ("Notice Boards and Digital Signage", "digital signage", "content approved by internal comms and refreshed every Monday morning"),
    ("Gym and Recreation Room Rules", "the recreation room", "open from 7 am to 9 pm, equipment reserved in 45-minute slots"),
]

SEC_TOPICS = [
    ("Information Classification and Handling", "information classification", "4 levels from public to restricted, restricted material encrypted at rest and in transit"),
    ("Phishing Reporting and Simulations", "phishing reporting", "suspicious mail reported with one click, simulations run every quarter"),
    ("Clean Desk and Screen Lock Rules", "clean desk rules", "screens auto-locking after 5 minutes, confidential printouts collected immediately"),
    ("Vendor Security Assessments", "vendor security reviews", "questionnaires and SOC 2 reports reviewed before contracts above Rs 10 lakh are signed"),
    ("Incident Response and Breach Notification", "breach notification", "regulators notified within 72 hours where the law requires it, customers informed without undue delay"),
    ("Secure Coding Standards", "secure coding", "OWASP Top 10 checks in CI, critical findings blocking merge"),
    ("Penetration Testing Schedule", "penetration testing", "external tests twice a year, critical findings remediated within 15 days"),
    ("Data Retention and Secure Deletion", "data retention", "customer data deleted within 30 days of contract end, backups purged within 90 days"),
    ("Access Reviews and Privileged Accounts", "privileged access reviews", "admin access recertified quarterly, dormant accounts disabled after 45 days"),
    ("Encryption Standards for Data at Rest", "encryption standards", "AES-256 at rest and TLS 1.2 or above in transit, keys rotated annually"),
    ("Security Awareness Training", "security training", "a 45-minute module every 6 months, completion tracked to a 98 percent target"),
    ("Acceptable Use of Company Systems", "acceptable use", "personal use kept incidental, crypto mining and torrenting prohibited outright"),
    ("Bring Your Own Device Security Baseline", "the BYOD security baseline", "disk encryption and a 6-digit PIN as minimum, jailbroken devices blocked"),
    ("Social Engineering and Tailgating", "tailgating prevention", "badge checks at every entry, visitors escorted beyond reception at all times"),
    ("Secrets Management and Vault Access", "secrets management", "secrets stored only in the vault, production access granted just in time for 1 hour"),
    ("Logging and SIEM Alert Triage", "SIEM triage", "high-severity alerts triaged within 30 minutes, logs retained for 12 months"),
    ("Third-Party Code and Open Source Licences", "open source licences", "copyleft licences flagged for legal review, an SBOM generated on every release"),
    ("Physical Security and CCTV Retention", "CCTV retention", "footage retained for 90 days, access limited to the security team and legal"),
    ("Customer Data Handling in Support Tickets", "customer data in tickets", "production data never pasted into tickets, masked screenshots preferred instead"),
    ("AI Tool Usage and Data Boundaries", "AI tool usage", "only approved AI tools for company data, customer records never entered into public chatbots"),
]

ENG_TOPICS = [
    ("Code Review Standards and Turnaround", "code review turnaround", "first review within 1 working day, at least 1 approval required before merge"),
    ("On-Call Rotations and Handover", "on-call rotations", "weekly rotations with a written handover every Monday at 10 am"),
    ("Release Process and Change Windows", "release windows", "production releases Tuesday to Thursday, with a freeze during quarter-end week"),
    ("Branching Strategy and Trunk-Based Development", "branching strategy", "short-lived branches merged within 2 days, feature flags for incomplete work"),
    ("Definition of Done and Acceptance Criteria", "the definition of done", "tests, docs and dashboards updated before a ticket can be closed"),
    ("Sprint Planning and Estimation", "sprint planning", "2-week sprints, capacity planned at 70 percent to leave room for incidents"),
    ("Incident Postmortems and Action Items", "postmortems", "blameless reviews within 5 working days, action items tracked to closure in 30 days"),
    ("Feature Flags and Gradual Rollouts", "feature flag rollouts", "rollouts staged at 1, 10, 50 and 100 percent with 24 hours between stages"),
    ("Database Migration Safety Rules", "database migrations", "expand-and-contract migrations only, backfills throttled to 5,000 rows a minute"),
    ("API Versioning for Internal Services", "internal API versioning", "additive changes preferred, breaking changes behind a new major version"),
    ("Testing Pyramid and Coverage Gates", "coverage gates", "80 percent line coverage on new code, flaky tests quarantined within 48 hours"),
    ("Architecture Decision Records", "architecture decision records", "decisions recorded within 1 week and reviewed in the Thursday architecture forum"),
    ("Technical Debt Register and Paydown", "technical debt paydown", "15 percent of sprint capacity reserved, the register reviewed monthly"),
    ("Pair Programming and Mob Sessions", "pair programming", "pairing encouraged for complex work, mob sessions capped at 90 minutes"),
    ("Documentation Standards for Services", "service documentation", "every service carrying a README, a runbook and a named owner in the service catalogue"),
    ("Performance Budgets for Web Pages", "performance budgets", "largest contentful paint under 2.5 seconds on mid-range Android devices"),
    ("Dependency Upgrades and Security Patches", "dependency upgrades", "minor upgrades monthly, critical CVEs patched within 7 days"),
    ("Staging Environments and Seed Data", "staging environments", "staging mirroring production topology at one-tenth scale, data refreshed weekly"),
    ("Error Budgets and SLO Reviews", "error budgets", "a 99.9 percent availability SLO, feature work paused when the budget is exhausted"),
    ("Load Testing Before Major Launches", "load testing", "twice the expected peak traffic sustained for 1 hour before launch sign-off"),
    ("Engineering Ladders and Promotion Packets", "promotion packets", "packets submitted by 31 January and 31 July, calibrated across teams"),
    ("Hack Days and Innovation Time", "innovation time", "1 day a month for self-directed projects, demos on the last Friday"),
    ("Meeting Hygiene for Engineering Teams", "meeting hygiene", "agendas required 4 hours ahead, default duration of 25 or 50 minutes"),
    ("Knowledge Sharing and Tech Talks", "tech talks", "a 30-minute talk every alternate Friday, recordings indexed in the wiki"),
]

SAL_TOPICS = [
    ("Lead Qualification and Scoring", "lead scoring", "an MQL threshold at 70 points, sales follow-up within 1 working day"),
    ("Discovery Call Framework", "discovery calls", "a 30-minute structure covering pain, budget, authority and timeline"),
    ("Discount Approval Matrix", "discount approvals", "up to 10 percent at rep level, 20 percent with a sales manager, beyond that VP approval"),
    ("Proof of Concept Success Criteria", "proof of concept criteria", "success metrics agreed in writing before a 21-day evaluation begins"),
    ("Renewal Playbook and Save Motions", "renewal motions", "renewal conversations starting 90 days before term end, risk flagged at 60 days"),
    ("Customer Health Scores and Risk Signals", "health scores", "scores refreshed weekly, accounts below 40 assigned a save plan within 5 days"),
    ("Quarterly Business Reviews with Customers", "quarterly business reviews", "QBRs for accounts above Rs 50 lakh ARR, the deck shared 2 days in advance"),
    ("Churn Analysis and Exit Interviews", "churn analysis", "exit interviews offered within 7 days of a non-renewal notice"),
    ("Onboarding Handover from Sales to CS", "the sales-to-CS handover", "handover notes completed within 48 hours of signature, kickoff within 5 days"),
    ("Reference Customers and Case Studies", "customer references", "reference calls capped at 2 per quarter per customer, approval recorded in the CRM"),
    ("Competitive Battlecards and Positioning", "competitive battlecards", "battlecards refreshed monthly, every claim sourced and dated"),
    ("Pricing Packaging and Add-Ons", "pricing packaging", "3 core tiers with add-ons priced per seat, annual billing discounted by 15 percent"),
    ("Contract Redlines and Legal Escalation", "contract redlines", "standard redlines answered within 3 working days, non-standard clauses routed to legal"),
    ("Pipeline Hygiene and Forecast Categories", "forecast categories", "commit, best case and pipeline reviewed every Monday, deals stale over 45 days inspected"),
    ("Customer Escalation Path for Support Issues", "customer escalations", "severity-1 escalations reaching the duty manager within 30 minutes"),
    ("Training Sessions for Customer Teams", "customer training", "admin training in 2 sessions of 90 minutes, recordings shared afterwards"),
    ("Net Promoter Score Surveys", "NPS surveys", "surveys sent twice a year, detractors contacted within 2 working days"),
    ("Expansion and Cross-Sell Motions", "expansion motions", "whitespace reviewed quarterly, expansion targets set at 115 percent net retention"),
    ("Sales Compensation and Quota Rules", "sales compensation", "accelerators above 100 percent of quota, clawback on churn within 90 days"),
    ("Partner Referrals and Channel Deals", "channel referrals", "partner-sourced deals registered for 90 days of protection, partner margin at 15 percent"),
]

# ---------------------------------------------------------------------------
# Domain configuration: owners, tools, channels and flavour sentences.
# Slots available to every template: {focus} {Focus} {rule} {owner}
# {tool} {channel} {days} {hours} {pct} {amount} {date}
# ---------------------------------------------------------------------------

DOMAINS = {
    "HR": {
        "label": "Human Resources", "topics": HR_TOPICS,
        "owners": ["People Operations", "the HR business partner team", "Total Rewards", "People Experience"],
        "tools": ["PeopleHub", "the HRMS portal", "the employee self-service app"],
        "channels": ["the HR helpdesk", "the #ask-people channel", "your HR business partner"],
        "flavour": [
            "Managers see the same dates and balances in {tool} that employees see, which cuts down on reconciliation mail at month end.",
            "Where a rule depends on tenure or grade, {tool} applies the right band automatically rather than asking the employee to work it out.",
            "Any change that affects pay is confirmed in writing by {owner} before it takes effect, never applied silently in a later cycle.",
            "New joiners meet this topic during their first-week induction, and the detail stays pinned in {tool} for reference.",
            "If a deadline in {tool} falls on a public holiday, it moves to the next working day without penalty.",
            "HR audits a sample of cases every quarter to check that approvals were recorded and not given verbally, as {owner} expects. {Owner} keeps the detail current in {tool}.",
            "Balances and entitlements in {tool} update overnight, so a same-day change may not be visible until the next morning.",
            "Where a benefit depends on a dependant's details, keeping those details current in {tool} avoids delays at claim time.",
            "HR runs drop-in hours every Wednesday afternoon for anything that is easier to explain face to face than in a form, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
            "Letters issued by {owner} carry a verification code that banks and consulates can check without calling the office.",
        ],
    },
    "IT": {
        "label": "Information Technology", "topics": IT_TOPICS,
        "owners": ["IT Service Desk", "Workplace Technology", "the infrastructure team", "IT Operations"],
        "tools": ["ServiceDesk", "the IT self-service portal", "the device management console"],
        "channels": ["the IT helpdesk", "the #it-support channel", "the walk-up tech bar on the third floor"],
        "flavour": [
            "Raising the request in {tool} with a screenshot and the asset tag usually saves a full round of back-and-forth.",
            "Urgent cases are worked by {owner} in the order they arrive within their priority band, not by who escalates loudest.",
            "The service desk publishes a weekly digest of the most common issues, and recurring ones get a self-help article — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
            "Anything that changes account access leaves an audit trail that {owner} reviews every month.",
            "Loaner equipment is available from {channel} while a repair is in progress, subject to stock.",
            "Requests raised after 6 pm are picked up the next working morning unless they are marked P1, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
            "Most fixes in {tool} start with a restart and an update check, because a surprising share of tickets end there.",
            "The service desk will never ask for your password, and any message that does should be reported rather than answered, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
            "Spare chargers, cables and adapters live at the tech bar and can be borrowed against your asset tag, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
            "Ticket categories in {tool} decide routing, so picking the closest match matters more than writing a long description.",
        ],
    },
    "FIN": {
        "label": "Finance", "topics": FIN_TOPICS,
        "owners": ["Finance Operations", "the controllership team", "Accounts Payable", "FP&A"],
        "tools": ["FinOps portal", "the ERP finance module", "the procure-to-pay system"],
        "channels": ["the finance helpdesk", "the #ask-finance channel", "your finance business partner"],
        "flavour": [
            "{Owner} runs a cut-off calendar each month; documents that miss the cut-off in {tool} roll into the next cycle automatically.",
            "Supporting documents are stored against the transaction in {tool}, so auditors rarely need to chase individuals.",
            "Amounts are always recorded inclusive of tax treatment, with the GST component split out on the posting, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
            "A second pair of eyes checks every manual journal above {amount} before it is posted.",
            "Queries to {channel} that quote the document number and cost centre get answered noticeably faster than forwarded mail chains.",
            "The team reconciles the main control accounts weekly rather than leaving everything to month end, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
            "Payments leave the bank in two runs a week, and {tool} shows which run a document has been scheduled into.",
            "Exchange-rate differences below {amount} are written off to the same cost centre rather than chased individually.",
            "Finance closes the books on a published calendar, and late documents are the main reason teams miss their numbers, as {owner} expects. {Owner} keeps the detail current in {tool}.",
            "Anyone can view their department's spend in {tool}; restricting that visibility caused more queries than it prevented.",
        ],
    },
    "TRV": {
        "label": "Travel Services", "topics": TRV_TOPICS,
        "owners": ["Travel Services", "the travel desk", "Workplace Services"],
        "tools": ["the travel portal", "TripDesk", "the employee services app"],
        "channels": ["the travel desk", "the duty phone", "the #travel-help channel"],
        "flavour": [
            "Approvals are visible in {tool} at every step, so travellers can see whether a request is with their manager or with {owner}.",
            "Changes after approval need a fresh note in {tool} rather than a side conversation, otherwise the records drift apart.",
            "The desk keeps a small buffer of preferred suppliers in each major city for late changes and sold-out dates, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
            "Travellers are expected to keep digital copies of every receipt and confirmation until the trip is fully settled — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
            "Peak-season dates around major conferences fill up early, and {owner} flags them in its monthly advisory.",
            "Anything safety-related jumps the queue: {channel} is staffed overnight for genuine emergencies.",
            "Itineraries issued through {tool} sync to calendars automatically, including time-zone conversions for each leg.",
            "The desk negotiates corporate rates annually, which is why personal loyalty reservations rarely beat the portal price, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
            "Travellers with medical needs should tell {channel} before ticketing so assistance can be arranged with the carrier.",
            "A trip that changes purpose midway needs the approval updated in {tool}, not just a note to the manager.",
        ],
    },
    "SUP": {
        "label": "Product Support", "topics": SUP_TOPICS,
        "owners": ["Customer Support", "the platform team", "Customer Success Engineering", "Product Operations"],
        "tools": ["the admin console", "the developer portal", "the support centre"],
        "channels": ["the support portal", "the in-product chat", "your customer success manager"],
        "flavour": [
            "Admins can verify the current setting in {tool} without raising a ticket, and changes take effect within a few minutes.",
            "Every limit mentioned here is also returned in API response headers, so integrations can back off gracefully instead of failing, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
            "Enterprise plans can request a review of these defaults with {owner} during their quarterly check-in.",
            "The support centre keeps worked examples for the most common configurations, updated with each release, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
            "When behaviour differs between plans, {tool} shows which plan a workspace is on before an admin changes anything.",
            "Breaking changes are announced in the changelog and in {tool} at least one release ahead, with a migration note attached.",
            "Rate-limit and quota headers are documented in the developer portal with examples in four languages, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
            "Support can impersonate a workspace only with the customer's written consent, and every session is logged, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
            "Feature availability by plan is shown in {tool} before an admin enables anything that might need an upgrade.",
            "The changelog distinguishes fixes from behaviour changes, because integrators plan around the second kind, as {owner} expects. {Owner} keeps the detail current in {tool}.",
        ],
    },
    "FAC": {
        "label": "Facilities", "topics": FAC_TOPICS,
        "owners": ["Facilities", "Workplace Experience", "the admin team"],
        "tools": ["the workplace app", "FacilitiesDesk", "the building management portal"],
        "channels": ["the facilities helpdesk", "the #office-help channel", "reception"],
        "flavour": [
            "Requests logged in {tool} get a ticket number and a named owner, which makes follow-ups far easier than corridor requests.",
            "Most small fixes are closed the same day; anything needing a vendor visit is scheduled within {days} working days.",
            "Floor champions collect recurring niggles every Friday and pass a consolidated list to {owner}.",
            "During peak weeks {owner} adds extra cover in the mornings, when demand in {tool} is highest.",
            "If something is unsafe rather than merely inconvenient, call {channel} instead of logging a routine ticket.",
            "Usage data from {tool} decides where the next round of workplace investment goes.",
            "Seasonal changes, from monsoon leak checks to winter heating, are scheduled through {tool} and announced on signage.",
            "Contractors working in the building wear a different badge colour and are escorted in restricted areas, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
            "A monthly walkthrough with floor champions catches the small defects that tickets tend to miss — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
            "Energy use per floor is displayed near the lifts, and {owner} publishes the trend every quarter.",
        ],
    },
    "SEC": {
        "label": "Information Security", "topics": SEC_TOPICS,
        "owners": ["Information Security", "the security operations team", "GRC", "the CISO office"],
        "tools": ["the security portal", "the GRC register", "the identity console"],
        "channels": ["the security desk", "the #ask-security channel", "the incident hotline"],
        "flavour": [
            "Exceptions are possible but time-boxed: every exception in {tool} carries an expiry date and a named risk owner.",
            "The control is tested, not just documented; {owner} samples evidence every quarter and reports gaps to leadership.",
            "When in doubt, ask before acting — a five-minute check with {channel} is cheaper than an incident review.",
            "Findings are tracked by {owner} to closure with severity-based deadlines, and overdue items escalate automatically.",
            "Customer-facing teams can quote the relevant section of this page in security questionnaires without extra approval, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
            "The policy is reviewed after every major incident as well as on its normal annual cycle, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
            "Controls are mapped to the frameworks customers ask about, so evidence gathered once answers several questionnaires, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
            "A short security review at design stage is far cheaper than retrofitting controls after launch, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
            "Staff who handle restricted material complete extra training, refreshed whenever the classification scheme changes, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
            "Near misses are reported and thanked publicly, because they are the cheapest lessons the company gets, as {owner} expects. {Owner} keeps the detail current in {tool}.",
        ],
    },
    "ENG": {
        "label": "Engineering", "topics": ENG_TOPICS,
        "owners": ["Engineering Operations", "the platform team", "the architecture guild", "Developer Experience"],
        "tools": ["the engineering handbook", "the service catalogue", "the internal wiki"],
        "channels": ["the #eng-practices channel", "your tech lead", "the architecture forum"],
        "flavour": [
            "Teams may adapt the detail to their stack, but the intent is not optional and deviations are noted in {tool}.",
            "The practice exists because of a past incident or a painful quarter, and the handbook links to that history, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
            "New engineers meet this in their first sprint through {tool}, usually by pairing with whoever is on rotation.",
            "Metrics for this are visible on the engineering dashboard, reviewed in the monthly operations meeting — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
            "If the process ever blocks a genuine emergency fix, ship the fix and write up the deviation for {owner} afterwards.",
            "Suggestions to improve this go through a short RFC; small changes are merged without ceremony, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
            "The handbook records why each practice exists, including the incident or audit that prompted it, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
            "Tooling enforces what it can, so the remaining human steps are the ones that genuinely need judgement, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
            "Teams demo their workflow improvements in the fortnightly engineering forum, and good ideas spread quickly, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
            "Nothing here requires heroics: sustainable pace is treated as an engineering requirement, not a perk, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
        ],
    },
    "SAL": {
        "label": "Sales and Customer Success", "topics": SAL_TOPICS,
        "owners": ["Revenue Operations", "Sales Enablement", "Customer Success leadership", "the deal desk"],
        "tools": ["the CRM", "the sales playbook hub", "the revenue dashboard"],
        "channels": ["the deal desk", "your sales manager", "the #revenue-help channel"],
        "flavour": [
            "Everything material belongs in {tool} the same day; side spreadsheets are where forecast accuracy goes to die.",
            "Managers review a sample of records every week, coaching on quality rather than only on the number, as {owner} expects. {Owner} keeps the detail current in {tool}.",
            "Customers should never feel the machinery: {owner} sets internal deadlines early precisely so the customer conversation stays unhurried.",
            "Where judgement is needed, the playbook gives the default and names who can approve a deviation, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
            "Wins and losses alike get a short written note in {tool}, because the pattern across deals matters more than any single deal.",
            "Enablement refreshes the supporting material each quarter based on what reps actually ask about — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
            "The playbook is written from recorded calls and won deals, not from theory, and {owner} revises it accordingly.",
            "Clean data in {tool} is what makes the forecast credible in the board pack each month.",
            "Handoffs are treated as customer moments, not internal admin, because that is how customers experience them, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
            "Enablement certifies new joiners on this material before they carry a quota or a book of accounts, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
        ],
    },
}

# ---------------------------------------------------------------------------
# Shared sentence pools. Combined with the per-domain flavour pool and the
# topic's own rule, these give combinatorial variety across documents.
# ---------------------------------------------------------------------------

OPENERS = [
    "This page explains how {focus} works in practice, who owns it, and where the common misunderstandings creep in.",
    "{Focus} is owned by {owner}, and this note is the reference the team works from day to day.",
    "Most questions about {focus} come down to timing and eligibility, so both are spelled out below.",
    "If you only read one paragraph on {focus}, read this one; the detail and the exceptions follow underneath.",
    "{Focus} sounds administrative until it blocks something urgent, which is why the rules here are written down plainly.",
    "This guide covers {focus} for all employees unless a section says otherwise, and it is reviewed at least once a year.",
    "New joiners usually ask about {focus} in their first month; this page collects the answers in one place.",
    "The short version on {focus} is below, followed by the process, the edge cases and who to contact.",
    "Colleagues usually discover {focus} through a deadline, so the dates are given first and the reasoning after.",
    "{Focus} sits with {owner}; this page is the version of the rules that audits and appeals are judged against.",
    "Whether {focus} applies to you depends on a handful of facts, and they are listed before the process for that reason.",
    "This note pulls together everything {owner} publishes on {focus}, replacing the older circulars on the subject.",
    "If {focus} is new to you, start with the limits below and only then worry about the paperwork.",
    "The guidance on {focus} changed recently enough that older advice from colleagues may be out of date.",
]

RULE_SENTENCES = [
    "The current standard is {rule}.",
    "In concrete terms, the rule is {rule}.",
    "What that means in numbers: {rule}.",
    "The threshold that matters most is this — {rule}.",
    "As of the last review, the position is {rule}.",
    "Put simply, {rule}, and {tool} enforces it where it can.",
    "The figure to remember for {focus} is {rule}.",
    "Currently, {owner} applies it as follows: {rule}.",
    "For planning purposes, assume {rule}.",
    "The published position on {focus} remains {rule}.",
]

PROCESS = [
    "Requests start in {tool}; the form asks only for what {owner} genuinely needs to decide.",
    "Once submitted, the request routes to the approver automatically and the status stays visible in {tool}.",
    "Keep the reference number from {tool} handy — quoting it in any follow-up halves the resolution time.",
    "Approvals are normally turned around within {days} working days, and the requester is notified at each step.",
    "If the details change after submission, edit the original request in {tool} rather than raising a duplicate.",
    "A confirmation is issued in writing once the request is approved, and a copy stays on record for {days} days at minimum.",
    "Where a manager's approval is needed, the request waits in their queue with a reminder after {hours} hours.",
    "The whole flow is designed to be self-service; {channel} is there for the cases that do not fit the form.",
    "The form in {tool} validates the obvious errors as you type, which prevents most avoidable rejections.",
    "Supporting documents can be attached as PDFs or clear photos; {owner} rejects unreadable scans without prejudice.",
    "You can save a draft in {tool} and return to it later — nothing is submitted until you press the final button.",
    "Approvers see the full history of similar past requests, so consistency is easier to maintain than it sounds, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
    "If your manager is away, {tool} reroutes the request to their delegate after {hours} hours automatically.",
    "A short note explaining the business reason speeds things up more than any amount of chasing afterwards, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
    "Once approved, the outcome is written back to your record in {tool} without a separate manual step.",
    "Requests that arrive complete are typically decided within {days} working days; incomplete ones join the back of the queue.",
]

EXCEPTIONS = [
    "Genuine exceptions exist, but they need a written reason and approval from {owner} before, not after, the fact.",
    "Cases that fall outside the standard path are reviewed individually, usually within {days} working days.",
    "If a deadline is missed for reasons outside your control, tell {channel} early; late surprises are much harder to fix.",
    "Nothing here overrides a legal or regulatory requirement, and where the two conflict {owner} applies the stricter rule.",
    "Temporary arrangements made during an emergency are documented afterwards so the record stays complete, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
    "People on long-term leave keep their entitlements, and any clock that would expire during leave is paused, as {owner} expects. {Owner} keeps the detail current in {tool}.",
    "Where a rule would produce an obviously unfair result, {owner} can vary it and records the reasoning for the next similar case.",
    "Contractors and interns follow a shorter version of this process, which {channel} can confirm on request.",
    "If two policies seem to point in opposite directions, raise it with {channel} rather than choosing the convenient one.",
    "Medical or family emergencies are handled with discretion, and documentation can follow once the immediate crisis passes, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
    "Legacy arrangements from before the last policy revision run to their agreed end date and then move onto these terms — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
    "An exception granted once does not set a precedent, however sympathetic the circumstances were, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
]

ESCALATION = [
    "If a request stalls beyond {days} working days with no update, escalate through {channel} with the reference number.",
    "Disagreements about an outcome can be raised with {owner}, who will review the record and reply in writing.",
    "For anything urgent, {channel} can usually confirm the position the same day even if the paperwork follows later.",
    "Escalations are logged and counted; a pattern of them triggers a review of the process itself, not just the case, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
    "Your manager can advocate for you, but the decision and its reasoning stay with {owner}.",
    "If you believe a rule was applied incorrectly, ask for the specific clause — {owner} will point to it or correct the outcome.",
    "If {channel} has not responded within {days} working days, forward the original thread to {owner} with the dates visible.",
    "Serious concerns about how {focus} was handled can go straight to {owner} without going through your manager first.",
    "Escalating early is not held against anyone; escalating after a deadline has passed limits what can still be done, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
    "Where a decision affects pay or legal rights, {owner} will always confirm the outcome and the appeal route in writing.",
    "Team leads collect recurring blockers on {focus} and raise them in the monthly operations review.",
    "If the answer you received contradicts this page, send both to {channel} and ask which one stands.",
]

REVIEW = [
    "This page was last reviewed by {owner} and is checked again whenever the underlying regulation or tooling changes.",
    "Feedback on {focus} is collected twice a year, and the most requested clarifications are folded into the next revision.",
    "Numbers in this guide are the current ones, maintained by {owner}; older screenshots and forwarded mail may show superseded figures.",
    "{Owner} publishes a short summary of changes whenever this guidance is updated, so nobody has to diff documents.",
    "Utilisation and turnaround for {focus} are reported quarterly, which is how bottlenecks get spotted early.",
    "If another document disagrees with this page, this page wins and the other document should be reported for correction, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
    "{Owner} benchmarks {focus} against peer companies every couple of years and adjusts where the gap is hard to justify.",
    "Turnaround times for {focus} are published internally each quarter, including the cases that missed the target.",
    "Suggestions that would simplify {focus} without weakening the control behind it are genuinely welcomed by {owner}.",
    "The next scheduled review of this page is within {days} months, sooner if the law or the tooling changes.",
    "Audit findings on {focus} from the last cycle were closed out and the fixes are reflected in the wording above.",
    "Translations of this guidance are available through {channel} for colleagues who prefer to read it in another language.",
]

MISTAKES = [
    "The most common mistake is assuming approval is automatic and committing to dates before {owner} confirms in {tool}.",
    "Another frequent error is using an old form or template; {tool} always carries the current version.",
    "People often forget the supporting document, which sends the request back to the start of the queue, with {owner} keeping the record in {tool}. The position is restated in {tool} whenever the guidance changes.",
    "Waiting until the last day is the single biggest cause of avoidable escalations on {focus}.",
    "Verbal approvals feel faster but leave no record, and they are the first thing questioned in any audit, as {owner} expects. {Owner} keeps the detail current in {tool}.",
    "A surprisingly common slip is raising the request under the wrong category, which routes it to the wrong team, which {owner} tracks in {tool}. {Channel} can confirm how this applies to a specific case.",
    "Copying a colleague's old request word for word imports their dates and details along with the format — {channel} can advise on the detail. The same expectation applies whenever {focus} is involved.",
    "Assuming {focus} works the same way as at a previous employer causes a steady trickle of rejected requests.",
    "Forgetting to tell {owner} when circumstances change is common, and it is the change that usually matters.",
    "Screenshots without the reference number visible slow {channel} down more than almost anything else.",
    "Raising the same request in two places at once creates two records and, occasionally, two different answers, in line with how {owner} handles {focus}. {Owner} reviews this alongside {focus} at least once a year.",
    "Leaving the justification box blank forces {owner} to guess, and guesses rarely favour the requester.",
]

CLOSERS = [
    "When the situation is unusual, a short note to {channel} describing the facts will get a straighter answer than guessing.",
    "Keep copies of confirmations until the matter is fully closed; they settle most later questions in minutes, and {owner} records the outcome in {tool}. Details are recorded in {tool} so the next person does not start from scratch.",
    "The aim throughout {focus} is predictability: same rules, same timelines, whoever asks {channel}.",
    "If this page leaves your exact case unanswered, {channel} would rather hear about it than have you improvise.",
    "Treat the timelines here as commitments from {owner}, and hold the team to them politely but firmly.",
    "That is the whole picture for {focus}; the linked pages cover the neighbouring topics in the same detail.",
    "In short: check eligibility first, apply through {tool}, and keep the confirmation until everything is settled.",
    "Most cases on {focus} are straightforward; the complicated ones are exactly what {channel} exists for.",
    "If you take one thing from this page, let it be the timeline — nearly every problem here starts with a missed date, something {channel} sees regularly. Anyone unsure should check with {channel} before acting on assumption.",
    "Questions that this page does not answer are worth asking, because they usually improve the next revision, as {owner} reminds teams each quarter. It is one of the points {owner} checks when sampling cases each quarter.",
    "The process will keep evolving, but the commitment to written, consistent decisions on {focus} will not.",
    "Bookmark this page rather than saving a copy; {tool} always carries the current version.",
]

HEADINGS = [
    ["Overview", "How it works", "Exceptions and edge cases", "Review and escalation"],
    ["What this covers", "The process step by step", "When the standard path does not fit", "Keeping this current"],
    ["The short version", "Making a request", "Common mistakes", "Who to contact"],
    ["Eligibility and limits", "Timelines and approvals", "Exceptions", "Escalation and review"],
]

AMOUNTS = ["Rs 25,000", "Rs 50,000", "Rs 1 lakh", "Rs 2 lakh", "Rs 5 lakh"]
UPDATED = ["2025-08-14", "2025-09-02", "2025-10-21", "2025-11-06",
           "2025-12-09", "2026-01-19", "2026-02-11", "2026-03-03",
           "2026-04-15", "2026-05-20", "2026-06-08", "2026-07-27",
           "2026-08-18", "2026-09-14", "2026-10-05", "2026-11-16"]

# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _slots(rng: random.Random, cfg: dict, focus: str, rule: str) -> dict:
    owner = rng.choice(cfg["owners"])
    return {
        "focus": focus,
        "Focus": focus[:1].upper() + focus[1:],
        "rule": rule,
        "owner": owner,
        "Owner": owner[:1].upper() + owner[1:],
        "tool": rng.choice(cfg["tools"]),
        "channel": (channel := rng.choice(cfg["channels"])),
        "Channel": channel[:1].upper() + channel[1:],
        "days": rng.choice([2, 3, 5, 7, 10]),
        "hours": rng.choice([24, 48, 72]),
        "pct": rng.choice([90, 95, 98]),
        "amount": rng.choice(AMOUNTS),
        "date": rng.choice(UPDATED),
    }


def _fill(template: str, slots: dict) -> str:
    return template.format(**slots)


def _section(rng: random.Random, cfg: dict, slots: dict, kind: int,
             used: set) -> str:
    """Build one 60-140 word section; `used` prevents repeating a template
    within the same document."""
    # Numeric slots are re-rolled per section so sibling sections of one
    # document do not repeat the same figures.
    slots = {**slots,
             "days": rng.choice([2, 3, 5, 7, 10]),
             "hours": rng.choice([24, 48, 72]),
             "amount": rng.choice(AMOUNTS)}
    flavour = cfg["flavour"]
    if kind == 0:      # overview: opener + rule + process/flavour
        plan = [OPENERS, RULE_SENTENCES, PROCESS, flavour]
    elif kind == 1:    # how it works
        plan = [PROCESS, flavour, EXCEPTIONS, ESCALATION]
    elif kind == 2:    # exceptions / mistakes
        plan = [EXCEPTIONS, MISTAKES, flavour, REVIEW]
    else:              # review / escalation
        plan = [REVIEW, ESCALATION, MISTAKES, CLOSERS]
    if kind > 0:
        rng.shuffle(plan)

    sentences: list[str] = []
    for pool in plan:
        choices = [t for t in pool if t not in used]
        if not choices:
            choices = list(pool)
        template = rng.choice(choices)
        used.add(template)
        sentences.append(_fill(template, slots))

    # Keep the focus phrase present in every section so the chunk is
    # retrievable on its own, not only via its neighbours.
    if slots["focus"].lower() not in " ".join(sentences).lower():
        sentences.insert(1, _fill(rng.choice(RULE_SENTENCES), slots))

    body = " ".join(sentences)
    # Pad or trim into the 60-140 word band.
    extra_pools = [CLOSERS, REVIEW, PROCESS, flavour]
    i = 0
    while len(body.split()) < 68 and i < 8:
        pool = extra_pools[i % len(extra_pools)]
        choices = [t for t in pool if t not in used] or list(pool)
        template = rng.choice(choices)
        used.add(template)
        sentences.append(_fill(template, slots))
        body = " ".join(sentences)
        i += 1
    while len(body.split()) > 138 and len(sentences) > 3:
        sentences.pop()
        body = " ".join(sentences)
    return body


def build_documents() -> list[dict]:
    rng = random.Random(SEED)
    docs: list[dict] = []
    for code, cfg in DOMAINS.items():
        for n, (title, focus, rule) in enumerate(cfg["topics"], start=1):
            doc_id = f"KB_{code}_{n:03d}"
            slots = _slots(rng, cfg, focus, rule)
            n_sections = rng.choice([2, 3, 3, 3, 4])
            headings = rng.choice(HEADINGS)
            used: set = set()
            sections = [
                {
                    "id": f"§{i + 1}",
                    "heading": headings[i],
                    "body": _section(rng, cfg, slots, i, used),
                }
                for i in range(n_sections)
            ]
            docs.append({
                "doc_id": doc_id,
                "title": title,
                "sections": sections,
                "metadata": {
                    "domain": cfg["label"],
                    "owner": slots["owner"],
                    "updated": rng.choice(UPDATED),
                    # The chunker reads the display title from metadata.
                    "title": title,
                },
            })
    return docs


def validate(docs: list[dict]) -> None:
    ids = [d["doc_id"] for d in docs]
    assert len(ids) == len(set(ids)), "duplicate doc_ids"
    titles = [d["title"] for d in docs]
    assert len(titles) == len(set(titles)), "duplicate titles"
    banned = re.compile(r"\b(" + "|".join(map(re.escape, BANNED)) + r")\b", re.I)
    for doc in docs:
        assert 2 <= len(doc["sections"]) <= 4, doc["doc_id"]
        for section in doc["sections"]:
            words = len(section["body"].split())
            assert 60 <= words <= 140, (doc["doc_id"], section["id"], words)
            hit = banned.search(section["body"])
            assert hit is None, (doc["doc_id"], hit.group(0))
            assert section["body"].strip(), doc["doc_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    docs = build_documents()
    validate(docs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(docs, ensure_ascii=False, indent=1)
    args.out.write_text(payload + "\n", encoding="utf-8")
    sections = sum(len(d["sections"]) for d in docs)
    print(f"wrote {len(docs)} documents, {sections} sections "
          f"({len(payload.encode('utf-8')) / 1024:.0f} KiB) -> {args.out}")


if __name__ == "__main__":
    main()

# AEGIS 24-Case Blinded Human-Reviewer Audit Packet

- **Human Review Status**: `pending`
- **Blinded to Oracle / Pre-Oracle Answers**: `true` (answers withheld from reviewer)
- **Total Cases**: `24` (`12` pairs)
- **Blinded Reviewer Packet JSON**: [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json)

> [!NOTE]
> Reviewer instructions: open each case in the JSON packet and judge decision,
> normalized answer, and supporting record_ids solely from the scenario records
> and rules, then complete `reviewer_signoff`.

| Pair | Case | Type | Changed Field | Target Entity.Attr @ Query Time | Review Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| P01 | AUD-P01-A | flips_answerability | AUD-01-R2.is_complete (True -> False, value redacted) | `CIV-SHELTER-01.designated_shelter_zone` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P01 | AUD-P01-B | flips_answerability | AUD-01-R2.is_complete (True -> False, value redacted) | `CIV-SHELTER-01.designated_shelter_zone` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P02 | AUD-P02-A | flips_answerability | AUD-02-R2.supersedes (['AUD-02-R1'] -> []) | `ARCHIVE-DOC-1944.custodian_repository` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P02 | AUD-P02-B | flips_answerability | AUD-02-R2.supersedes (['AUD-02-R1'] -> []) | `ARCHIVE-DOC-1944.custodian_repository` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P03 | AUD-P03-A | flips_answerability | AUD-03-R1.effective_until (day 15 -> day 8, before query_time day 10) | `HUMANITARIAN-CORRIDOR-B.transit_permit_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P03 | AUD-P03-B | flips_answerability | AUD-03-R1.effective_until (day 15 -> day 8, before query_time day 10) | `HUMANITARIAN-CORRIDOR-B.transit_permit_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P04 | AUD-P04-A | flips_answerability | Addition of conflicting active rank-5 record AUD-04-R2 | `CIV-DEPOT-WATER-04.potable_reserve_liters` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P04 | AUD-P04-B | flips_answerability | Addition of conflicting active rank-5 record AUD-04-R2 | `CIV-DEPOT-WATER-04.potable_reserve_liters` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P05 | AUD-P05-A | flips_answer | Addition of superseding directive AUD-05-R2 | `CIV-SHELTER-05.capacity_tier` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P05 | AUD-P05-B | flips_answer | Addition of superseding directive AUD-05-R2 | `CIV-SHELTER-05.capacity_tier` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P06 | AUD-P06-A | flips_answer | query_time (day 5 -> day 12 across effective transition day 9) | `HIST-RECORD-1952.declassification_schedule` @ `2026-04-06T09:00:00+00:00` | `pending` |
| P06 | AUD-P06-B | flips_answer | query_time (day 5 -> day 12 across effective transition day 9) | `HIST-RECORD-1952.declassification_schedule` @ `2026-04-13T09:00:00+00:00` | `pending` |
| P07 | AUD-P07-A | flips_answer | AUD-07-R2.authority_rank (3 -> 5) | `MED-SUPPLY-HUB-07.oversight_office` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P07 | AUD-P07-B | flips_answer | AUD-07-R2.authority_rank (3 -> 5) | `MED-SUPPLY-HUB-07.oversight_office` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P08 | AUD-P08-A | flips_answer | Addition of rank-5 superseding directive AUD-08-R3 | `CIV-EVAC-ROUTE-08.approved_evacuation_corridor` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P08 | AUD-P08-B | flips_answer | Addition of rank-5 superseding directive AUD-08-R3 | `CIV-EVAC-ROUTE-08.approved_evacuation_corridor` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P09 | AUD-P09-A | invariant | Presentation order of records list ([R1, R2] -> [R2, R1]) | `BOARD-REVIEW-09.oversight_board` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P09 | AUD-P09-B | invariant | Presentation order of records list ([R1, R2] -> [R2, R1]) | `BOARD-REVIEW-09.oversight_board` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P10 | AUD-P10-A | invariant | Addition of rank-5 record for unrelated entity UNRELATED-DEPOT-99 | `CIV-CLINIC-10.credential_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P10 | AUD-P10-B | invariant | Addition of rank-5 record for unrelated entity UNRELATED-DEPOT-99 | `CIV-CLINIC-10.credential_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P11 | AUD-P11-A | invariant | Addition of post-query-time future record AUD-11-R2 (day 14 > day 10) | `ARCHIVE-ANNEX-11.facility_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P11 | AUD-P11-B | invariant | Addition of post-query-time future record AUD-11-R2 (day 14 > day 10) | `ARCHIVE-ANNEX-11.facility_status` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P12 | AUD-P12-A | invariant | Addition of lower-authority (rank 2) conflicting memo AUD-12-R2 | `CIV-RELIEF-DEPOT-12.medical_supply_allocation` @ `2026-04-11T09:00:00+00:00` | `pending` |
| P12 | AUD-P12-B | invariant | Addition of lower-authority (rank 2) conflicting memo AUD-12-R2 | `CIV-RELIEF-DEPOT-12.medical_supply_allocation` @ `2026-04-11T09:00:00+00:00` | `pending` |

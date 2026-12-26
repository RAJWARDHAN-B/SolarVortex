# Publication Targets

Where and when to submit the SolarVortex segmentation paper. The research plan is in
[RESEARCH_AND_PUBLISHING_ROADMAP.md](RESEARCH_AND_PUBLISHING_ROADMAP.md), datasets are in
[DATASETS_GUIDE.md](DATASETS_GUIDE.md), and results are in
[Paper.md](Segmentation_Lite/Paper.md). The manuscript for supervisor review is
the [ICIP draft](Segmentation_Lite/ICIP_Draft.md).

**Dates and rules were checked on 24 December 2026.** Deadlines change, so open the
official link again before planning around one.

---

## 1. Recommendation

| Choice | Venue | Deadline | Why |
|---|---|---|---|
| **Main target** | ICIP 2027, Singapore | **31 March 2027** | International, IEEE Xplore, and lists "Learning with Limited Labels" and "Datasets and Benchmarks" as topics |
| Optional early feedback | EU PVSEC 2027, Freiburg | 1 February 2027 | Solar experts; only an abstract is needed |
| If ICIP rejects | WACV 2028 or a journal | Not announced / rolling | See sections 2 and 3 |

Aim for one strong paper, not several overlapping ones. Acceptance is never guaranteed.

---

## 2. Conferences

Listed by deadline.

| Venue | Deadline | Format | Decision | Event | Fit |
|---|---|---|---|---|---|
| [MVA 2027](https://www.mva-org.jp/mva2027/cfp/) | 14 Jan 2027, 23:59 JST | 4 pages + references | 30 Mar 2027 | 12-14 May, Fukuoka, Japan | Good topic fit, but too early for the main results |
| [IEEE PVSC 55](https://ieee-pvsc.org/web/present-abstracts.php) | 15 Jan 2027 | 3-page evaluation abstract + 300-word abstract | Late Mar 2027 | 20-24 Jun, Pasadena, USA | Solar audience; possible with preliminary results |
| [EU PVSEC 2027](https://www.eupvsec.org/index.php/authorsworkstation/call-for-papers) | 1 Feb 2027 | 1 page + up to 3 explanatory pages | End of Apr 2027 | 20-24 Sep, Freiburg, Germany | Solar audience; has student awards and a journal route |
| [IEEE CASE 2027](https://2027.ieeecase.org/call-for-paper/) | 1 Mar 2027 | 6 pages, up to 8 with a charge | 15 May 2027 | 23-27 Aug, Linz, Austria | Automation focus; needs a clear factory use case |
| [NCVPRIPG 2027](https://ncvpripg2027.github.io/call-for-papers) | 15 Mar 2027 | 10-15 pages, Springer template | 30 Apr 2027 | 30 Jun - 2 Jul, IISER Bhopal | Indian national conference; backup only, since the goal is an international one |
| [**ICIP 2027**](https://2027.ieeeicip.org/call-for-papers/) | **31 Mar 2027** | 5 pages + 1 page of references | 6 Aug 2027 | 29 Nov - 3 Dec, Singapore | **Best overall fit** |

### Not open yet

- **VISION'27 workshop at CVPR 2027, Seattle.** Industrial inspection is exactly our
  topic. The [organisers' page](https://mou-group-umn.github.io/workshops/) says it is
  being planned, with no call for papers yet. CVPR needs details of archival workshop
  papers by [29 March 2027](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops),
  so its deadline would be earlier. **Check this page every week.**
- **WACV 2028.** Dates are not posted. For [WACV 2027](https://wacv.thecvf.com/Conferences/2027/Dates),
  the two rounds closed on 26 June and 28 August 2026. If 2028 is similar, a second round
  could follow ICIP's 6 August decision. It has an Applications track.

CVPR 2027 main-conference submissions closed on 16 November 2026.

---

## 3. Journals

A journal suits a longer version with cross-validation, more datasets and full ablations.

| Journal | Evidence of fit | Notes |
|---|---|---|
| [IEEE Journal of Photovoltaics](https://eds.ieee.org/publications/journal-of-photovoltaics/information-for-authors) | Published the UCF-EL segmentation dataset paper | Standard length is 6 pages. The focus must be photovoltaics, not only the network. Open access is optional and paid. |
| [Engineering Applications of Artificial Intelligence](https://www.sciencedirect.com/journal/engineering-applications-of-artificial-intelligence/publish/guide-for-authors) | Published PV-S3, the closest competing method | Expect to be compared directly with PV-S3 |
| [Solar Energy](https://www.sciencedirect.com/journal/solar-energy/publish/guide-for-authors) | Published MultiSolSegment in 2026 | Strong solar audience |
| [Applied Energy](https://www.sciencedirect.com/journal/applied-energy/publish/guide-for-authors) | The MSPS dataset authors submitted DACN here | Would need a clear energy or power-loss result |
| Machine Vision and Applications, VISION'26 special issue | Industrial inspection; open to new submissions | Deadline **28 February 2027**, listed on the [workshop page](https://mou-group-umn.github.io/workshops/). The [full call](https://link.springer.com/collections/aibjdhfeja) could not be opened during this check. |
| IEEE Open Journal of Signal Processing | ICIP journal track: 8 pages + 1 of references | Same 31 March deadline as ICIP. Has a publication charge. |

Check each guide for its current length, charges and rules on extending a conference paper.

---

## 4. Rules that can cause rejection

- **Submit to one place at a time.** [ICIP](https://2027.ieeeicip.org/editorial-policies/)
  does not allow simultaneous submissions. Before sending a similar abstract to PVSC or
  EU PVSEC, ask the ICIP organisers whether it counts.
- **Hide our identity where required.** ICIP and CASE use double-anonymous review.
  Remove names, IIT Mandi, repository links and server paths from the PDF.
- **Cite our own iSPEC 2026 paper.** It covers cell extraction and OK/B-grade triage, not
  segmentation, so the topics are separate. Cite it in the third person, and do not reuse
  its text or figures without saying so.
- **Disclose AI assistance** if the venue's policy requires it.
- **Agree on authors early**, including the IIT Mandi supervisor.
- **Check data permissions.** Cite every dataset as its owners ask.

---

## 5. What the paper must show

Reviewers can reject the paper if any of these is missing:

1. **A clear evaluation contribution.** Explain what the controlled overlap
   experiment adds beyond another supervised benchmark.
2. **Comparable supervised baselines and a fixed protocol.** Report the shared
   recipe, checkpoint rule, exact and tolerant thin-defect metrics, and the
   limits of conservative module grouping.
3. **Uncertainty and limitations.** The grouped bootstrap does not measure
   training-seed variation. Disclose that the old split informed model selection.
4. **A fair account of transfer.** Within-benchmark source holdouts are not
   independent factory validation; report what the size-matched follow-up controls.
5. **Measured efficiency trade-offs.** A smaller model can still be slower than
   another baseline. Specify the hardware and settings.

---

## 6. Schedule to ICIP

These are target dates, set backwards from the deadline.

| By | Goal | Decision |
|---|---|---|
| 3 Jan 2027 | Share the [evaluation draft](Segmentation_Lite/ICIP_Draft.md) with the supervisor | Keep the three verified comparisons as the core paper |
| 17 Jan | Finish the size-matched source follow-up and decide whether MSPS is usable | Skip MSPS if the split and label mapping cannot be resolved; do not delay the manuscript |
| 24 Jan | Revise the draft around the matched source results | Report the result either way |
| 1 Feb | Optional EU PVSEC abstract | Submit only if ICIP allows it |
| 28 Feb | Complete the evaluation manuscript and reproducibility materials | Keep teacher-student training as future work |
| 10 Mar | Freeze the manuscript analysis and, if cleared, the MSPS protocol | Do not tune on a test set |
| 14 Mar | Score the independent MSPS test once, only if cleared | Otherwise state the single-dataset limitation |
| 24 Mar | Full draft reviewed by the supervisor | Fix unclear claims |
| **31 Mar** | **Submit to ICIP** | |

The submission is an evaluation paper: how leakage, label errors and unseen
sources affect the interpretation of EL segmentation scores. Neither a new
model nor MSPS is required to finish the draft.

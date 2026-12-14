"""Kit facts, copied from the vendor manuals named in each entry.

Every volume, ratio and time the planner uses comes from here. If a number is
not in the manual, the entry says so in `not_in_manual` and the planner treats
it as a starting point the operator must confirm.

Sources (downloaded 6 Dec 2026):
- IP-One: Revvity HTRF IP-One Gq kit, parts 62IPAPEB/C/J, manual version 11 of
  October 2025. https://resources.revvity.com/pdfs/rvty_ls_manual_62IPAPEB-62IPAPEC-62IPAPEJ.pdf
- cAMP Gs: Revvity HTRF cAMP Gs Dynamic kit, parts 62AM4PEB/C/J, manual
  version 11 of October 2025. https://resources.revvity.com/pdfs/rvty_ls_manual_62AM4PEB-62AM4PEC-62AM4PEJ.pdf
- cAMP Gi: Revvity HTRF cAMP Gi kit, parts 62AM9PEB/C/J, manual version 7 of
  October 2025. https://resources.revvity.com/pdfs/rvty_ls_manual_62AM9PEB-62AM9PEC-62AM9PEJ.pdf
- beta-arrestin: Eurofins DiscoverX PathHunter eXpress beta-Arrestin Human and
  Ortholog GPCR Assay, user manual 70-255 revision 6.
  https://www.cosmobio.co.jp/product/uploads/document/DRX_70-255-PathHunter-eXpress-Beta-Arrestin-Human-and-Ortholog-Assay_REV6_1.pdf
  (Eurofins' own copy of 70-247/70-255 returned a 404 page on 6 Dec 2026.)
"""
from __future__ import annotations

KITS = {
    "ip1": {
        "kit": "HTRF IP-One Gq detection kit (Revvity 62IPAPEB/C/J)",
        "manual": "Revvity IP-One Gq manual, version 11, October 2025",
        "url": "https://resources.revvity.com/pdfs/rvty_ls_manual_62IPAPEB-62IPAPEC-62IPAPEJ.pdf",
        "coupling": "Gq",
        "readout": "HTRF, terbium cryptate donor; read 665 nm and 620 nm",
        "ratio": "665/620 x 10^4 (manual p4, p6)",
        "plate": "384-well low volume white, 20 uL final (manual p6); other formats: "
                 "scale every addition proportionally (manual p6)",
        # 384-well low-volume volumes, uL per well, in order (manual p5)
        "steps_384": [
            ("cells", 7.0, "cells in Stimulation Buffer 2 (1X)"),
            ("compound", 7.0, "compound at 2X in Stimulation Buffer 2"),
            ("incubate", None, "seal, 37 C, optimized period 30 min to 2 h (manual p5)"),
            ("acceptor", 3.0, "IP1 d2 reagent working solution"),
            ("donor", 3.0, "IP1 Tb cryptate antibody working solution"),
            ("incubate", None, "lid, 1 h at room temperature (manual p5)"),
            ("read", None, "HTRF reader set for terbium cryptate"),
        ],
        "compound_factor": 2.0,
        "neg_control": "cells + buffer, then 3 uL Lysis & Detection Buffer instead of IP1 d2, "
                       "then cryptate (manual p5)",
        "neg_control_replaces": "acceptor",
        "stim_minutes_default": 60,
        "stim_minutes_range": "30 to 120 (manual p5: optimize)",
        "detect_minutes": 60,
        # standard curve (manual p3-p4): working nM, final nM in the 20 uL well
        "standards_final_nM": [0.0, 1.9, 7.7, 30.1, 120.4, 481.6, 1925.0, 7700.0],
        "standards_working_nM": [0.0, 2.7, 11.0, 43.0, 172.0, 688.0, 2750.0, 11000.0],
        "standard_well_uL_384": 14.0,
        "standard_curve_ic50_nM": 100.0,   # manual p5, PHERAstar Plus, 1 h RT
        "standard_curve_sb": 20.0,         # manual p5
        "buffer": "Stimulation Buffer 2, diluted 5X to 1X with distilled water (manual p3)",
        "buffer_label": "Stimulation Buffer 2 (1X)",
        "buffer_recipe": "1 volume Stimulation Buffer 2 (5X) + 4 volumes distilled water (manual p3)",
        "detect_cover": "lid",      # manual p5: put the lid on, 1 h at room temperature, remove the lid and read
        "detection_recipe": "each in its own vial: 1 volume reconstituted reagent + 5 volumes Lysis & Detection "
                            "Buffer 5 (1,000-test kit, 6X stocks), or + 19 volumes Lysis & Detection Buffer 6 "
                            "(20,000 and 100,000-test kits, 20X stocks) (manual p3)",
        "detection_stability": "working solutions keep up to 6 days at 2-8 C (manual p2)",
        "cryptate_filter": "filter a cryptate working solution made from frozen stock before use (manual p2)",
        # manual p3: Std7 = 50 uL reconstituted standard + 950 uL buffer; each next standard 50 uL of the one before
        # + 150 uL buffer; Std0 150 uL buffer
        "standards_recipe": {"top": "50 uL reconstituted IP1 standard + 950 uL", "top_uL": 1000.0, "take_uL": 50.0,
                             "buffer_uL": 150.0, "std0_uL": 150.0, "page": "manual p3"},
        "plate_96": "the kit is sized for 384-well low volume or HTRF 96-well low volume plates at 20 uL; other "
                    "formats need the cell density re-optimized for the well area (manual p6)",
        "not_in_manual": [
            "cells per well (manual: optimize so basal and stimulated IP1 sit between IC10 and IC90)",
            "stimulation time inside 30 min to 2 h",
            "solvent limit (we hold final DMSO at 0.5 percent)",
        ],
    },
    "camp_gs": {
        "kit": "HTRF cAMP Gs Dynamic kit (Revvity 62AM4PEB/C/J)",
        "manual": "Revvity cAMP Gs Dynamic manual, version 11, October 2025",
        "url": "https://resources.revvity.com/pdfs/rvty_ls_manual_62AM4PEB-62AM4PEC-62AM4PEJ.pdf",
        "coupling": "Gs",
        "readout": "HTRF, europium cryptate donor; read 665 nm and 620 nm",
        "ratio": "665/620 x 10^4 (manual p5, p7)",
        "plate": "384-well low volume, 20 uL; 96 half-well at 100 uL by proportional scaling (manual p7)",
        "steps_384": [
            ("cells", 5.0, "cells in Stimulation Buffer 1 + IBMX"),
            ("compound", 5.0, "test compound at 2X in Stimulation Buffer 1 + IBMX 0.5 mM"),
            ("incubate", None, "seal, appropriate time at 37 C (manual p6)"),
            ("acceptor", 5.0, "cAMP-d2 working solution"),
            ("donor", 5.0, "anti-cAMP Eu cryptate antibody working solution"),
            ("incubate", None, "seal, appropriate time at RT; standard curve uses 1 h (manual p4, p6)"),
            ("read", None, "HTRF reader set for Eu3+ cryptate"),
        ],
        "compound_factor": 2.0,
        "neg_control": "cells + buffer, then 5 uL Lysis & Detection Buffer instead of cAMP-d2, "
                       "then cryptate (manual p6)",
        "neg_control_replaces": "acceptor",
        "dispense_separately": "Conjugate solutions must be prepared in individual vials and "
                               "dispensed separately (manual p2)",
        "ibmx": "0.5 mM recommended in the stimulation buffer (manual p3, p6)",
        "stim_minutes_default": 30,
        "stim_minutes_range": "manual: appropriate time; 30 min is our starting point",
        "detect_minutes": 60,
        "standards_final_nM": [0.0, 0.17, 0.69, 2.78, 11.1, 44.5, 178.0, 712.0],
        "standards_working_nM": [0.0, 0.69, 2.78, 11.1, 44.5, 178.0, 712.0, 2848.0],
        "standard_well_uL_384": 5.0,   # plus 5 uL stimulation buffer (manual p4)
        "standard_buffer_uL_384": 5.0,
        "standard_curve_ic50_nM": 5.6,
        "standard_curve_sb": 15.0,
        "buffer": "Stimulation Buffer 1 (1X) + IBMX 0.5 mM, made just before use (manual p2-p3)",
        "buffer_label": "Stimulation Buffer 1 + IBMX 0.5 mM",
        "buffer_recipe": "1 volume Stimulation Buffer 1 (5X) + 4 volumes distilled water (manual p3); then 1 uL IBMX "
                         "500 mM (in DMSO) per mL, just before use (manual p2-p3: 40 uL + 39,960 uL)",
        "ibmx_mM": 0.5,
        "ibmx_dmso_pct": 0.1,       # the 500 mM stock is in 100% DMSO: 1 uL per mL
        "detect_cover": "seal",     # manual p6 steps 8-9: seal, 1 h at room temperature, remove the seal and read
        "detection_recipe": "each conjugate in its own vial: 1 volume reconstituted reagent + 4 volumes Lysis & "
                            "Detection Buffer 1 (1,000-test kit, 5X stocks), or + 19 volumes Lysis & Detection "
                            "Buffer 2 (20,000 and 100,000-test kits, 20X stocks) (manual p2-p3)",
        "detection_stability": "working solutions: 2-8 C, use within 24 h, do not freeze (manual p2)",
        "cryptate_filter": "filter a cryptate working solution made from frozen stock before use (manual p2)",
        # manual p4: Std7 = the reconstituted standard; each next standard 20 uL of the one before + 60 uL buffer
        "standards_recipe": {"top": "the reconstituted cAMP standard (volume on the vial label)", "top_uL": None,
                             "take_uL": 20.0, "buffer_uL": 60.0, "std0_uL": 60.0, "page": "manual p4"},
        "plate_96": "the manual's 96 format is the half-area well at 100 uL (manual p7); cell density depends on "
                    "the well",
        "not_in_manual": [
            "stimulation time (manual: appropriate time)",
            "cells per well (manual: optimize to IC10-IC90)",
        ],
    },
    "camp_gi": {
        "kit": "HTRF cAMP Gi kit (Revvity 62AM9PEB/C/J)",
        "manual": "Revvity cAMP Gi manual, version 7, October 2025",
        "url": "https://resources.revvity.com/pdfs/rvty_ls_manual_62AM9PEB-62AM9PEC-62AM9PEJ.pdf",
        "coupling": "Gi",
        "readout": "HTRF, europium cryptate donor; read 665 nm and 620 nm",
        "ratio": "665/620 x 10^4 (manual p5, p7)",
        "plate": "384-well low volume, 20 uL",
        "steps_384": [
            ("cells", 5.0, "cells"),
            ("compound", 4.0, "test compound at 2.5X"),
            ("incubate", None, "seal, appropriate time at 37 C (manual p6, step 3)"),
            ("forskolin", 1.0, "forskolin; negative control gets 1 uL Stimulation Buffer 1 (step 4)"),
            ("incubate", None, "seal, appropriate time at 37 C (step 5)"),
            ("donor", 5.0, "cAMP Eu-cryptate reagent (step 6)"),
            ("acceptor", 5.0, "anti cAMP-d2 working solution; negative control gets Lysis & Detection Buffer (step 7)"),
            ("incubate", None, "seal, 1 h at room temperature (step 8)"),
            ("read", None, "HTRF reader set for Eu3+ cryptate"),
        ],
        "compound_factor": 2.5,
        "neg_control": "cells, 4 uL buffer, 1 uL buffer instead of forskolin, cryptate, then "
                       "Lysis & Detection Buffer instead of anti cAMP-d2 (manual p6)",
        "neg_control_replaces": "acceptor",
        "stim_minutes_default": 30,
        "fsk_minutes_default": 30,
        "stim_minutes_range": "manual: appropriate time",
        "detect_minutes": 60,
        "standards_final_nM": [0.0, 0.17, 0.69, 2.78, 11.1, 44.5, 178.0, 712.0],
        "standards_working_nM": [0.0, 0.69, 2.78, 11.1, 44.5, 178.0, 712.0, 2848.0],
        "standard_well_uL_384": 5.0,
        "standard_buffer_uL_384": 5.0,
        "standard_curve_ic50_nM": 3.0,
        "standard_curve_sb": 31.0,
        "buffer": "Stimulation Buffer 1 (1X) + IBMX 0.5 mM",
        "buffer_label": "Stimulation Buffer 1 + IBMX 0.5 mM",
        "buffer_recipe": "1 volume Stimulation Buffer 1 (5X) + 4 volumes distilled water (manual p3); then 1 uL IBMX "
                         "500 mM (in DMSO) per mL, just before use (manual p2-p3: 40 uL + 39,960 uL)",
        "ibmx_mM": 0.5,
        "ibmx_dmso_pct": 0.1,
        # manual p3: 10 mM stock in DMSO; dilute 1/5 in DMSO first (no precipitate), then into the stimulation
        # buffer at the strength wanted, just before use (p2). The final concentration is the user's to optimize.
        "forskolin": {"stock_mM": 10.0, "predilution_mM": 2.0,
                      "recipe": "predilute the 10 mM stock 1/5 in DMSO (2 mM: 40 uL + 160 uL DMSO), then dilute "
                                "that into the stimulation buffer with IBMX, just before use (manual p2-p3)"},
        "detect_cover": "seal",     # manual p6 steps 8-9
        "detection_recipe": "each conjugate in its own vial: 1 volume reconstituted reagent + 4 volumes Lysis & "
                            "Detection Buffer 8 (1,000-test kit, 5X stocks), or + 19 volumes (20,000 and "
                            "100,000-test kits, 20X stocks) (manual p2-p3)",
        "detection_stability": "working solutions: 2-8 C, use within 24 h, do not freeze (manual p2)",
        "standards_recipe": {"top": "the reconstituted cAMP standard (volume on the vial label)", "top_uL": None,
                             "take_uL": 20.0, "buffer_uL": 60.0, "std0_uL": 60.0, "page": "manual p4"},
        "plate_96": "the manual's 96 format is the half-area well at 100 uL (manual p7); cell density depends on "
                    "the well",
        "not_in_manual": [
            "forskolin final concentration (manual: prepare just before use; optimize)",
            "both 37 C incubation times",
        ],
    },
    "barr": {
        "kit": "PathHunter eXpress beta-Arrestin GPCR assay (Eurofins DiscoverX)",
        "manual": "DiscoverX user manual 70-255, revision 6",
        "url": "https://www.cosmobio.co.jp/product/uploads/document/DRX_70-255-PathHunter-eXpress-Beta-Arrestin-Human-and-Ortholog-Assay_REV6_1.pdf",
        "coupling": "beta-arrestin recruitment (enzyme fragment complementation)",
        "readout": "chemiluminescence, any standard luminescence reader (manual p22)",
        "plate": "96-well tissue-culture plates supplied in the kit; 384 needs protocol changes "
                 "from DiscoverX support (manual FAQ)",
        "steps_96": [
            ("cells", 100.0, "plate 100 uL eXpress cells per well in CP reagent; 24 or 48 h at 37 C, 5% CO2 (p9)"),
            ("compound", 10.0, "agonist at 11X in CP reagent with solvent (p10)"),
            ("incubate", None, "90 min at 37 C (p10)"),
            ("detection", 55.0, "detection working solution: 19 parts Cell Assay Buffer, 5 parts "
                                "Substrate Reagent 1, 1 part Substrate Reagent 2 (p22)"),
            ("incubate", None, "60 min at room temperature; do not pipette up and down or shake (p22)"),
            ("read", None, "luminescence"),
        ],
        "compound_factor": 11.0,
        "serial_dilution": "3-fold, 12 points, tube 1 = no-agonist control; 60 uL CP reagent in "
                           "tubes 1-11, 90 uL top in tube 12, carry 30 uL with a clean tip each step (p10)",
        "solvent_limit_pct": 1.0,   # "<= 1% solvent" (p8 and the FAQ)
        "plating_hours": "24 or 48 (cell-line datasheet decides)",
        "compound_minutes": 90,
        "detect_minutes": 60,
        "no_mix_after_detection": True,
        "cp_reagent_uL": 20000.0,        # 100-datapoint kit: 1 x 20.0 mL Cell Plating Reagent (contents, p7)
        "cell_suspension_uL": 12100.0,   # 0.1 mL vial + 0.5 mL + 11.5 mL CP reagent (p9)
        "cell_thaw": "thaw the cell vial at 37 C until a small ice crystal is left, add 0.5 mL pre-warmed CP "
                     "reagent, pipette gently, then transfer it at once into 11.5 mL pre-warmed CP reagent (p9)",
        "detection_recipe": "19 parts Cell Assay Buffer + 5 parts Substrate Reagent 1 + 1 part Substrate Reagent 2 "
                            "(p22)",
        "detection_parts": [19, 5, 1],
        "detection_stability": "the working solution is stable up to 8 h at room temperature (p22)",
        "detect_cover": "lid",           # not in the manual: the plate keeps its own lid
        "not_in_manual": [
            "cells per well (the vial gives one 96-well plate at 100 uL per well)",
            "signal-to-background",
        ],
    },
    "dye": {
        "kit": "food dye in water (no kit)",
        "manual": "none: motion and dilution check only",
        "url": "",
        "coupling": "none",
        "readout": "top-down camera colour and, if available, absorbance",
        "plate": "clear flat 96-well plate",
        "compound_factor": 1.0,
        "not_in_manual": ["everything: this run checks volumes, timing and dilution, not biology"],
    },
}


def kit(assay: str) -> dict:
    if assay not in KITS:
        raise KeyError(f"unknown assay {assay!r}; choose from {sorted(KITS)}")
    return KITS[assay]

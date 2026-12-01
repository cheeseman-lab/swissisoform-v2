"""Tests for the localization annotation module."""

from __future__ import annotations

from swissisoform.evidence.l1_localization.localization import LocalizationModule


class TestLocalizationModule:
    """Tests for LocalizationModule."""

    def test_annotate_by_key_found(self, config):
        """Provide predictions for a key, verify values returned."""
        predictions = {
            "my_key": {
                "deeploc": "Cytoplasm",
                "deeploc_signals": "Signal peptide",
                "deeploc_membrane": "Soluble",
            },
        }
        module = LocalizationModule(config, predictions=predictions)
        ann = module.annotate_by_key("my_key")
        assert ann["deeploc_prediction"] == "Cytoplasm"
        assert ann["deeploc_signals"] == "Signal peptide"
        assert ann["deeploc_membrane"] == "Soluble"

    def test_annotate_by_key_not_found(self, config):
        """Query missing key, verify all None."""
        module = LocalizationModule(config, predictions={})
        ann = module.annotate_by_key("missing_key")
        assert ann["deeploc_prediction"] is None
        assert ann["deeploc_signals"] is None
        assert ann["deeploc_membrane"] is None

    def test_annotate_by_key_partial(self, config):
        """Provide only deeploc fields, missing fields are None."""
        predictions = {
            "partial_key": {
                "deeploc": "Nucleus",
                # signals / membrane intentionally omitted
            },
        }
        module = LocalizationModule(config, predictions=predictions)
        ann = module.annotate_by_key("partial_key")
        assert ann["deeploc_prediction"] == "Nucleus"
        assert ann["deeploc_signals"] is None
        assert ann["deeploc_membrane"] is None

    def test_annotate_returns_all_keys(self, synthetic_tis, config):
        """annotate() returns every output key for each isoform protein."""
        from swissisoform.evidence.l1_localization.localization import (
            _DEEPLOC_COMPARTMENTS,
        )

        module = LocalizationModule(config)
        expected_keys = {
            "deeploc_prediction",
            "deeploc_signals",
            "deeploc_membrane",
            "deeploc_top_prob",
            *_DEEPLOC_COMPARTMENTS.values(),
        }
        for site in synthetic_tis:
            ann = module.annotate(site.isoform_protein)
            assert set(ann.keys()) == expected_keys

    def test_compartment_probs_threaded(self, synthetic_tis, config):
        """Per-compartment probabilities + top_prob reach the annotation dict."""
        tis_id = synthetic_tis[0].tis_id
        predictions = {
            tis_id: {
                "deeploc": "Nucleus",
                "deeploc_signals": "",
                "deeploc_membrane": "Soluble",
                "deeploc_prob_nucleus": 0.91,
                "deeploc_prob_cytoplasm": 0.06,
                "deeploc_top_prob": 0.91,
            }
        }
        module = LocalizationModule(config, predictions=predictions)
        ann = module.annotate_by_key(tis_id)
        assert ann["deeploc_top_prob"] == 0.91
        assert ann["deeploc_prob_nucleus"] == 0.91
        assert ann["deeploc_prob_cytoplasm"] == 0.06
        # A compartment not provided stays None, never KeyErrors.
        assert ann["deeploc_prob_peroxisome"] is None

    def test_annotate_by_key_tis_id(self, synthetic_tis, config):
        """Provide prediction for one tis_id, verify it's found."""
        tis_id = synthetic_tis[0].tis_id
        predictions = {
            tis_id: {
                "deeploc": "Cytoplasm",
                "deeploc_signals": "Signal peptide",
                "deeploc_membrane": "Soluble",
            },
        }
        module = LocalizationModule(config, predictions=predictions)
        ann = module.annotate_by_key(tis_id)
        assert ann["deeploc_prediction"] == "Cytoplasm"
        assert ann["deeploc_signals"] == "Signal peptide"
        assert ann["deeploc_membrane"] == "Soluble"

    def test_unmatched_protein_gets_none(self, synthetic_tis, config):
        """A protein with no prediction gets None values."""
        tis_id = synthetic_tis[0].tis_id
        predictions = {
            tis_id: {
                "deeploc": "Nucleus",
                "deeploc_signals": None,
                "deeploc_membrane": None,
            },
        }
        module = LocalizationModule(config, predictions=predictions)
        # Second site has no predictions
        ann = module.annotate(synthetic_tis[1].isoform_protein)
        assert ann["deeploc_prediction"] is None
        assert ann["deeploc_signals"] is None

    def test_module_scope(self, config):
        """Module SCOPE should be 'C'."""
        module = LocalizationModule(config)
        assert module.SCOPE == "C"

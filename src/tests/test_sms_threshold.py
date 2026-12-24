"""Birth mass, class and lifetime at the precursor boundaries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SMSBirthComponents
from sms import NewSMSRecord, SMSLiveAt

def test_precursor_boundaries():
    for mass, label in [(0, "none"), (99.99, "none"), (100, "EMS"), (101, "EMS"),
                        (999.99, "EMS"), (1000, "EMS"), (9999, "EMS"), (10000, "SMS")]:
        birth = SMSBirthComponents(BirthMassMsun=1e5, PredictedSeedMsun=mass,
                                   BirthTimeGyr=1.0, LifetimeMyr=3.0)
        live = label != "none"
        assert birth["ProductClass"] == label
        assert birth["CollisionProductBirthMsun"] == (mass if live else 0)
        assert birth["BHBirthMassMsun"] == (0 if live else mass)
        assert sum(birth[k] for k in ("OrdinaryBirthMassMsun", "CollisionProductBirthMsun", "BHBirthMassMsun")) == 1e5
        assert birth["BHFormationTimeGyr"] == (1.003 if live else 1.0 if mass else None)
        record = NewSMSRecord(Birth={**birth, "BirthRadiusKpc": 0.01}, GlobalIndex=1, HostBranchId=1)
        assert SMSLiveAt(Record=record, TimeGyr=1.002, BranchId=1) == live
        assert not SMSLiveAt(Record=record, TimeGyr=1.003, BranchId=1)


def test_sms_interface():
    import argparse
    from config import AddSMSArguments, ValidateSMSOptions
    parser = argparse.ArgumentParser(allow_abbrev=False)
    AddSMSArguments(Parser=parser)
    opts = vars(parser.parse_args(["--SMS"]))
    assert ValidateSMSOptions(**opts) == {"LifetimeMyr": 3.0}
    assert "temperature" not in parser.format_help().lower()
    assert ValidateSMSOptions(**vars(parser.parse_args([]))) is None

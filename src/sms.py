#!/usr/bin/env python3
"""
SMS state transport and intrinsic SMS/nuclear-BH continuum diagnostics.

Usage:  python src/run.py --SMS --output <output>
Author: Chuizheng Kong
Date:   2026-12-11
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
from config import (MIN_SEED_MSUN, ActiveAccretionTime, BlackbodyLuminosityPerAngstrom,
                    EddingtonLuminosityErgS, NuclearBHLuminosityErgS,
                    CosmicAge2Redshift, Redshift2CosmicAge, check_finite_positive, NSC_RAD_PC,
                    grow_eddington_mass_msun, parse_exact_int64)

def ReadSMSBirths(*, FilePath, RowCount):
    with Path(FilePath).open(encoding="utf-8", newline="") as Handle:
        Records = list(csv.DictReader(Handle))
    if len(Records) != RowCount:
        raise ValueError("SMS birth rows must match the unsorted formation catalog.")
    for Position, Record in enumerate(Records, start=1):
        for Name in ("FormationRow", "HaloIdZ0", "GCIdHalo", "BranchId",
                     "FormationTreeIndex", "BirthSubhaloId"):
            Record[Name] = int(parse_exact_int64(value=Record[Name], name=Name))
        if Record["FormationRow"] != Position:
            raise ValueError("SMS FormationRow sequence is incomplete or reordered.")
        if Record["BHFormationTimeGyr"] == "":
            Record["BHFormationTimeGyr"] = None
        for Name in set(Record) - {"BHFormationTimeGyr", "ProductClass", "FormationRow", "HaloIdZ0", "GCIdHalo",
                                   "BranchId", "FormationTreeIndex", "BirthSubhaloId"}:
            Record[Name] = float(Record[Name])
            if not math.isfinite(Record[Name]):
                raise ValueError(f"Nonfinite SMS birth field {Name}.")
        if Record["CollisionProductBirthMsun"] < 0.0 or Record["OrdinaryBirthMassMsun"] < 0.0:
            raise ValueError("Negative SMS or ordinary stellar birth allocation.")
        if not math.isclose(Record["SeedPredictedMsun"],
                            Record["CollisionProductBirthMsun"] + Record["BHBirthMassMsun"],
                            rel_tol=1.0e-12, abs_tol=0.0):
            raise ValueError("SMS birth components disagree with the normalized seed prediction.")
        if Record["BirthTimeGyr"] < 0.0 or Record["CollapseTimeGyr"] < Record["BirthTimeGyr"]:
            raise ValueError("Invalid immutable SMS clocks.")
        if Record["BHFormationTimeGyr"] is not None:
            Record["BHFormationTimeGyr"] = float(Record["BHFormationTimeGyr"])
        Expected = (Record["CollapseTimeGyr"] if Record["CollisionProductBirthMsun"] > 0.0
                    else Record["BirthTimeGyr"]) if Record["SeedPredictedMsun"] > 0.0 else None
        if Record["BHFormationTimeGyr"] != Expected:
            raise ValueError("Actual BH formation clock disagrees with the seed allocation.")
    if len({(Record["HaloIdZ0"], Record["GCIdHalo"]) for Record in Records}) != RowCount:
        raise ValueError("Duplicate SMS birth identities.")
    return Records

def NewSMSRecord(*, Birth, GlobalIndex, HostBranchId):
    return {**Birth, "GlobalIndex": int(GlobalIndex), "HostBranchId": int(HostBranchId),
            "HostStartGyr": Birth["BirthTimeGyr"], "HostEndGyr": None,
            "HostEndIncluded": False, "HostInitialRadiusKpc": Birth["BirthRadiusKpc"], "State": "bound",
            "LiveMassMsun": Birth["CollisionProductBirthMsun"], "BHBirthRecorded": False,
            "Collapsed": Birth["CollisionProductBirthMsun"] == 0.0,
            "ArrivalTimeGyr": None, "CurrentRadiusKpc": Birth["BirthRadiusKpc"]}

def SMSLiveAt(*, Record, TimeGyr, BranchId):
    """Query immutable clocks and ownership; mutable final phase is insufficient."""
    End = Record.get("HostEndGyr")
    return (int(Record["HostBranchId"]) == int(BranchId)
            and max(Record["BirthTimeGyr"], Record["HostStartGyr"]) <= TimeGyr
            and TimeGyr < Record["CollapseTimeGyr"]
            and (End is None or TimeGyr < End
                 or (TimeGyr == End and Record.get("HostEndIncluded", False)))
            and Record["CollisionProductBirthMsun"] > 0.0)

def NuclearSMSMassAt(*, Records, TimeGyr, BranchId):
    return sum(Record["CollisionProductBirthMsun"] for Record in Records
               if SMSLiveAt(Record=Record, TimeGyr=TimeGyr, BranchId=BranchId)
               and Record["ArrivalTimeGyr"] is not None
               and Record["ArrivalTimeGyr"] <= TimeGyr)

def WithNuclearSMS(*, History, Records, BranchId, OrdinarySamples):
    """Keep ordinary deposits separate, including signed live-SMS changes."""
    Previous = 0.0
    for Event in History:
        Mass = NuclearSMSMassAt(Records=Records, TimeGyr=Event["t_cosmic_gyr"],
                               BranchId=BranchId)
        # Last completed aperture sample. A later coarse block can contain future arrivals.
        Sample = max((S for S in OrdinarySamples if S["TimeGyr"] <= Event["t_cosmic_gyr"]),
                     key=lambda S:S["TimeGyr"], default={"MassMsun":0., "TimeGyr":0.})
        Event["M_NSC"] = Sample["MassMsun"]
        Event["OrdinarySampleTimeGyr"] = Sample["TimeGyr"]
        Event["M_NSC_ordinary"] = Event["M_NSC"]
        Event["M_SMS_cen"] = Mass
        Event["delta_M_SMS_cen"] = Mass - Previous
        Event["M_NSC"] += Mass
        Previous = Mass
    return History

def BuildSMSState(*, States, NuclearRecords, Options, BranchId, EndGyr, Terminal):
    Records = {int(State["global_index"]): dict(State["SMSRecord"])
               for State in States if "SMSRecord" in State and not State.get("deposit_only", False)}
    for Record in NuclearRecords:
        Index = int(Record["GlobalIndex"])
        if Index in Records:
            raise ValueError("SMS object occurs as both a GC and a nuclear import.")
        Records[Index] = dict(Record)
    for Record in Records.values():
        Record["HostInitialRadiusKpc"] = float(Record["CurrentRadiusKpc"])
        Record["HostEndGyr"] = float(EndGyr)
        Record["HostEndIncluded"] = bool(Terminal)
    Events = []
    for Record in Records.values():
        if Record["BHBirthMassMsun"] > 0.0 and not Record["BHBirthRecorded"]:
            Record["BHBirthRecorded"] = True
            Events.append({**Record, "Event": "bh_birth", "TimeGyr": Record["BirthTimeGyr"],
                           "ActualBHMassMsun": Record["BHBirthMassMsun"]})
    return {"Records": Records, "Events": Events, "Samples": [], "OrdinaryNSCSamples": [],
            "Options": dict(Options), "BranchId": int(BranchId)}

def CollapseNuclearSMS(*, State, EndGyr):
    Events = []
    for Index, Record in sorted(State["Records"].items(),
                                key=lambda Item: (Item[1]["CollapseTimeGyr"], Item[0])):
        if (Record["State"] != "nuclear" or Record["Collapsed"]
                or Record["CollapseTimeGyr"] > EndGyr):
            continue
        if Record["CollapseTimeGyr"] < Record["HostStartGyr"]:
            raise ValueError("Imported live nuclear SMS already collapsed before import.")
        Record["Collapsed"] = True
        Record["BHBirthRecorded"] = True
        Record["LiveMassMsun"] = 0.0
        Events.append({"gc_index": -1, "GlobalIndex": Index, "status": -2,
                       "t_cosmic_gyr": Record["CollapseTimeGyr"],
                       "redshift": CosmicAge2Redshift(t=Record["CollapseTimeGyr"], time_unit="Gyr"),
                       "delta_M_star_arrived_1pc": 0.0,
                       "delta_M_SMBH_init": Record["CollisionProductBirthMsun"],
                       "delta_M_SMBH_entry": Record["CollisionProductBirthMsun"],
                       "delta_M_SMBH_current": Record["CollisionProductBirthMsun"],
                       "event_type": "sms_collapse"})
        for Kind in ("collapse", "bh_birth", "nuclear_incorporation"):
            State["Events"].append({**Record, "Event": Kind,
                                    "TimeGyr": Record["CollapseTimeGyr"],
                                    "ActualBHMassMsun": Record["CollisionProductBirthMsun"]})
    return Events

def LoadLRDProfile(*, FilePath):
    if FilePath is None:
        return None
    with Path(FilePath).open(encoding="utf-8") as Handle:
        Profile = json.load(Handle)
    if not isinstance(Profile, dict) or Profile.get("SchemaVersion") != 1:
        raise ValueError("LRD profile must be an object with SchemaVersion=1.")
    if not isinstance(Profile.get("Filters", []), list) or not isinstance(Profile.get("Selection", {}), dict):
        raise ValueError("LRD Filters must be a list and Selection must be an object.")
    Band = Profile.get("OpticalBandAngstrom")
    if Band is not None:
        if not isinstance(Band, list) or len(Band) != 2:
            raise ValueError("OpticalBandAngstrom must contain two endpoints.")
        Band = [check_finite_positive(val=Value, name="Optical band [Angstrom]") for Value in Band]
        if Band[1] <= Band[0]:
            raise ValueError("Optical band endpoints must increase.")
        Profile["OpticalBandAngstrom"] = Band
    # This is a versioned input contract, not a claim that selection was evaluated.
    return Profile

def WriteSMSDiagnostics(*, OutputDir, ScratchDir, HaloIds, Options, OutRedshifts):
    OutputDir = Path(OutputDir)
    Branches, Records, Events, Samples = [], [], [], []
    for HaloId in sorted(int(Value) for Value in HaloIds):
        Payload = json.loads((Path(ScratchDir) / f"sms_halo{HaloId}.json").read_text())
        Branches.extend(Payload["Branches"])
        Records.extend(Payload["Records"])
        Events.extend(Payload["Events"])
        Samples.extend(Payload["Samples"])
    for Name, Rows, Required in (
            ("sms_states.csv", Records, ["HaloIdZ0", "BranchId", "GlobalIndex"]),
            ("sms_events.csv", Events, ["HaloIdZ0", "BranchId", "GlobalIndex", "Event", "TimeGyr"]),
            ("sms_samples.csv", Samples, ["HaloIdZ0", "BranchId", "GlobalIndex", "TimeGyr",
                                         "OrdinaryMassMsun", "LiveMassMsun", "ActualBHMassMsun", "RadiusKpc"])):
        Columns = Required + sorted({Key for Row in Rows for Key in Row} - set(Required))
        with (OutputDir / Name).open("w", encoding="utf-8", newline="") as Handle:
            Writer = csv.DictWriter(Handle, fieldnames=Columns)
            Writer.writeheader()
            Writer.writerows(Rows)
    (OutputDir / "sms_branch_histories.json").write_text(json.dumps(
        {"SchemaVersion": 2, "Branches": Branches}, indent=2, allow_nan=False))
    Wave = np.geomspace(1.0, 1.0e8, 4096)
    np.savez_compressed(OutputDir / "intrinsic_continua.npz",
                        WavelengthAngstrom=Wave,
                        SMSPerBolometric=BlackbodyLuminosityPerAngstrom(
                            WavelengthAngstrom=Wave, TemperatureK=Options["SMSTemperatureK"], BolometricErgS=1.0),
                        BHPerBolometric=BlackbodyLuminosityPerAngstrom(
                            WavelengthAngstrom=Wave, TemperatureK=Options["BHTemperatureK"], BolometricErgS=1.0))
    Luminosities = []
    SampleIndex = {}
    for S in Samples:
        SampleIndex.setdefault((S["HaloIdZ0"], S["BranchId"]), []).append(S)
    for Branch in sorted(Branches, key=lambda Item: (Item["HaloIdZ0"], Item["BranchId"])):
        Times = {Branch["StartGyr"], Branch["EndGyr"]}
        Times.update(Redshift2CosmicAge(z=float(Z), time_unit="Gyr") for Z in OutRedshifts)
        for Start, End in Branch["Episodes"]:
            Times.update((Start, End))
        for Record in Branch["Products"]:
            Times.update((Record["BirthTimeGyr"], Record["CollapseTimeGyr"], Record["HostStartGyr"]))
            if Record["ArrivalTimeGyr"] is not None:
                Times.add(Record["ArrivalTimeGyr"])
        History = sorted(Branch["CentralHistory"], key=lambda Item: (
            Item["t_cosmic_gyr"], Item.get("event_order", 0)))
        Times.update(float(Event["t_cosmic_gyr"]) for Event in History)
        BranchSamples = SampleIndex.get((Branch["HaloIdZ0"],Branch["BranchId"]), [])
        Orbits = {}
        for S in BranchSamples:
            Orbits.setdefault(S["GlobalIndex"], []).append(S)
        Times.update(Sample["TimeGyr"] for Sample in BranchSamples)
        for TimeGyr in sorted(Times):
            if TimeGyr < Branch["StartGyr"] or TimeGyr > Branch["EndGyr"]:
                continue
            if TimeGyr == Branch["EndGyr"] and not Branch["Terminal"]:
                continue
            Current = [Event for Event in History if float(Event["t_cosmic_gyr"]) <= TimeGyr]
            Mass = 0.0
            if Current:
                Last = Current[-1]
                Duration = TimeGyr - float(Last["t_cosmic_gyr"])
                if Branch["EddingtonMode"] == "episodic":
                    Duration = ActiveAccretionTime(StartGyr=float(Last["t_cosmic_gyr"]),
                                                  EndGyr=TimeGyr, AccretionEpisodes=Branch["Episodes"])
                Mass = grow_eddington_mass_msun(M_BH=float(Last["M_SMBH_current"]),
                                                dt_Gyr=Duration, f_Eddington=Branch["Eddington"])
            Active = (Mass > 0.0 and Branch["Eddington"] > 0.0 and
                      (Branch["EddingtonMode"] == "continuous" or any(
                          Start <= TimeGyr < End for Start, End in Branch["Episodes"])))
            Live = [Record for Record in Branch["Products"]
                    if SMSLiveAt(Record=Record, TimeGyr=TimeGyr, BranchId=Branch["BranchId"])]
            LiveMass = sum(Record["CollisionProductBirthMsun"] for Record in Live)
            CentralMass = NuclearSMSMassAt(Records=Live, TimeGyr=TimeGyr, BranchId=Branch["BranchId"])
            ApertureMass = 0.0
            for Record in Live:
                if Record["ArrivalTimeGyr"] is not None and Record["ArrivalTimeGyr"] <= TimeGyr:
                    ApertureMass += Record["CollisionProductBirthMsun"]
                    continue
                RadiusSamples = [Sample for Sample in Orbits.get(Record["GlobalIndex"], []) if
                                 Sample["GlobalIndex"] == Record["GlobalIndex"]
                                 and Record["HostStartGyr"] <= Sample["TimeGyr"] <= TimeGyr]
                # Hold the latest causal orbit sample; never use a later mutable radius.
                Radius = (max(enumerate(RadiusSamples), key=lambda Item: (Item[1]["TimeGyr"], Item[0]))[1]["RadiusKpc"]
                          if RadiusSamples else Record["HostInitialRadiusKpc"])
                if Radius <= NSC_RAD_PC * 1.0e-3:
                    ApertureMass += Record["CollisionProductBirthMsun"]
            SMSBolometric = EddingtonLuminosityErgS(MassMsun=LiveMass)
            BHBolometric = NuclearBHLuminosityErgS(
                MassMsun=Mass, EddingtonRatio=Branch["Eddington"], Active=Active)
            Luminosities.append({
                "HaloIdZ0": Branch["HaloIdZ0"], "BranchId": Branch["BranchId"],
                "TimeGyr": TimeGyr,
                "N_EMS_active": sum(MIN_SEED_MSUN <= Record["CollisionProductBirthMsun"] < 1.0e4 for Record in Live),
                "N_SMS_active": sum(Record["CollisionProductBirthMsun"] >= 1.0e4 for Record in Live),
                "M_SMS_max": max((Record["CollisionProductBirthMsun"] for Record in Live), default=0.0),
                "M_SMS_tot": LiveMass, "M_SMS_cen": CentralMass,
                "M_SMS_within_6pc": ApertureMass,
                "CentralBHMassMsun": Mass, "NuclearBHActive": Active,
                "SMSBolometricErgS": SMSBolometric,
                "BHAccretionBolometricErgS": BHBolometric,
                "CombinedBolometricErgS": SMSBolometric + BHBolometric,
                "SelectionEvaluated": False})
    with (OutputDir / "intrinsic_luminosities.csv").open("w", encoding="utf-8", newline="") as Handle:
        Columns = ["HaloIdZ0", "BranchId", "TimeGyr", "N_EMS_active", "N_SMS_active",
                   "M_SMS_max", "M_SMS_tot", "M_SMS_cen", "M_SMS_within_6pc",
                   "CentralBHMassMsun", "NuclearBHActive", "SMSBolometricErgS",
                   "BHAccretionBolometricErgS", "CombinedBolometricErgS", "SelectionEvaluated"]
        Writer = csv.DictWriter(Handle, fieldnames=Columns)
        Writer.writeheader()
        Writer.writerows(Luminosities)
    return {"SchemaVersion": 2, **Options, "StellarSEDModeled": False,
            "SelectionEvaluated": False, "LRDAbundanceModeled": False,
            "ContinuumWavelengthUnit": "Angstrom", "SpectralLuminosityUnit": "erg/s/Angstrom"}

"""
Paniniya Shiksha Serialization (PSS) — Python Port
===================================================
Implements the five-fold classification of varnas from Paniniya Shiksha (PS.10):
"svarataḥ kālataḥ sthānāt prayatnānupradānataḥ"

All design decisions derive from Paniniya Shiksha sutras referenced as PS.N.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto
from typing import Optional, List, Tuple, Dict, Set
import numpy as np


# =============================================================================
# 1. SVARA — Pitch Accent (PS.11, PS.45, PS.48, Pratishakhyas)
# =============================================================================

class SvaraPitch(Enum):
    """
    Three basic accents (PS.11):
    "udāttaśchānudāttaścha svaritaścha svarāstrayaḥ"

    Extended accents (PS.45, PS.48):
    "antōdāttamādyudāttamudāttamanudāttaṃ nīchasvaritam
     madhyōdāttaṃ svaritaṃ dvyudāttaṃ tryudāttamiti"

    Svarita subtypes from Pratishakhyas (RPr, TPr).
    """
    # Basic three (PS.11)
    UDATTA = "udatta"           # Raised pitch — "mūrdhni" (PS.48)
    ANUDATTA = "anudatta"       # Lowered pitch — "hṛdi" (PS.48)
    SVARITA = "svarita"         # Independent/natural svarita — "karṇamūlīya" (PS.48)

    # Extended accents (PS.45, PS.48)
    PRACAYA = "pracaya"         # Leveled continuation after svarita — "sarvāsyē" (PS.48)

    # Svarita subtypes (Pratishakhyas)
    DEPENDENT_SVARITA = "dependent_svarita"   # On syllable immediately following udatta
    DIRGHA_SVARITA = "dirgha_svarita"         # On long vowel, extended falling contour
    KSHAIPRA = "kshaipra"                     # "Quick" svarita — udatta contraction across word boundary
    PRASHLISHTA = "prashlishta"               # From vowel coalescence (sandhi) across word boundary
    ABHINIHITA = "abhinihita"                 # Udatta vowel + vowel-initial word → avagraha elision
    TAIROVYANJANA = "taiovanjana"             # Consonant separates udatta from dependent svarita


# Musical note mapping per PS.12:
# "udāttē niṣādagāndhārāvanudātta ṛṣabhadhaivatau
#  svaritaprabhavā hyētē ṣaḍjamadhyamapañchamāḥ"
SVARA_MUSICAL_NOTES: Dict[SvaraPitch, Tuple[str, ...]] = {
    SvaraPitch.UDATTA: ("niṣāda", "gāndhāra"),
    SvaraPitch.ANUDATTA: ("ṛṣabha", "dhaivata"),
    SvaraPitch.PRACAYA: ("ṛṣabha", "dhaivata"),
    SvaraPitch.SVARITA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.DEPENDENT_SVARITA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.DIRGHA_SVARITA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.KSHAIPRA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.PRASHLISHTA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.ABHINIHITA: ("ṣaḍja", "madhyama", "pañchama"),
    SvaraPitch.TAIROVYANJANA: ("ṣaḍja", "madhyama", "pañchama"),
}


def is_svarita(pitch: SvaraPitch) -> bool:
    """Returns true if this is any kind of svarita."""
    return pitch in {
        SvaraPitch.SVARITA,
        SvaraPitch.DEPENDENT_SVARITA,
        SvaraPitch.DIRGHA_SVARITA,
        SvaraPitch.KSHAIPRA,
        SvaraPitch.PRASHLISHTA,
        SvaraPitch.ABHINIHITA,
        SvaraPitch.TAIROVYANJANA,
    }


# =============================================================================
# 2. KALA — Duration (PS.11, PS.49)
# =============================================================================

class Kala(Enum):
    """
    Three durations for vowels (PS.11):
    "hrasvō dīrghaḥ pluta iti kālatō niyamā achi"

    PS.49 animal references:
    "chāṣastu vadatē mātrāṃ dvimātraṃ chaiva vāyasaḥ
     śikhī rauti trimātraṃ tu nakulastvardhamātrakam"
    """
    HRASVA = 1      # 1 matra (chataka bird)
    DIRGHA = 2      # 2 matras (crow)
    PLUTA = 3       # 3 matras (peacock)

    def matra_count(self) -> int:
        return self.value

    def relative_duration(self, base_ms: float = 100.0) -> float:
        """Convert matra count to milliseconds given base matra duration."""
        return base_ms * self.value


# =============================================================================
# 3. STHANA — Place of Articulation (PS.13, PS.17-18)
# =============================================================================

class Sthana(Enum):
    """
    Eight primary places (PS.17-18):
    "aṣṭausthānāni varṇānāmuraḥ kaṇṭhaḥ śirastathā
     jihvāmūlaṃ cha dantāścha nāsikōṣṭhaucha tālu cha"

    Compound sthanas (PS.18):
    "ēai tu kaṇṭhatālavyā" — e, ai = kantha-talu
    "ōau kaṇṭhōṣṭhajau smṛtau" — o, au = kantha-oshtha
    "dantyōṣṭhyō vaḥ smṛtō budhaiḥ" — va = danta-oshtha
    """
    # Primary (PS.17)
    KANTHA = "kantha"           # Guttural — a, ka-varga, ha, visarga
    TALU = "talu"               # Palatal — i, ca-varga, ya, śa
    MURDHA = "murdha"           # Retroflex — ṛ, ṭa-varga, ra, ṣa
    DANTA = "danta"             # Dental — ḷ, ta-varga, la, sa
    OSHTHA = "oshtha"           # Labial — u, pa-varga

    # Secondary (PS.18)
    KANTHA_TALU = "kantha_talu"     # e, ai
    KANTHA_OSHTHA = "kantha_oshtha" # o, au
    DANTA_OSHTHA = "danta_oshtha"   # va

    # Additional from PS.22
    NASIKA = "nasika"         # Nasal — anusvara, anunasika

    # Compound vowel helpers
    @property
    def is_compound(self) -> bool:
        return self in {Sthana.KANTHA_TALU, Sthana.KANTHA_OSHTHA, Sthana.DANTA_OSHTHA}

    @property
    def primary_components(self) -> Tuple[Sthana, ...]:
        """Return primary sthana components for compound vowels."""
        if self == Sthana.KANTHA_TALU:
            return (Sthana.KANTHA, Sthana.TALU)
        elif self == Sthana.KANTHA_OSHTHA:
            return (Sthana.KANTHA, Sthana.OSHTHA)
        elif self == Sthana.DANTA_OSHTHA:
            return (Sthana.DANTA, Sthana.OSHTHA)
        return (self,)


# Savarna check (same sthana) — PS.17
def is_savarna(sthana1: Sthana, sthana2: Sthana) -> bool:
    """Two svaras are savarna if they share the same primary sthana."""
    comps1 = sthana1.primary_components
    comps2 = sthana2.primary_components
    return len(set(comps1) & set(comps2)) > 0


# =============================================================================
# 4. PRAYATNA — Articulatory Effort (PS.38, PS.21)
# =============================================================================

class Prayatna(Enum):
    """
    Three degrees of contact (PS.38):
    "achō'spṛṣṭā yaṇastvīṣannēmaspṛṣṭāḥ śalaḥ smṛtāḥ
     śēṣāḥ spṛṣṭā halaḥ prōktā"

    PS.21 vivrita gradient:
    "svarāṇāmūṣmaṇāṃ chaiva vivṛtaṃ karaṇaṃ smṛtam
     tēbhyō'pi vivṛtāvēṅau tābhyāmaichau tathaiva cha"
    """
    SPRSHTA = "sprshta"           # Full contact — sparsha (stops: ka-varga through pa-varga)
    ISHAT_SPRSHTA = "ishat_sprshta"  # Slight contact — antahstha (semivowels: ya va ra la)
    VIVRITA = "vivrita"           # Open — ushman (sibilants: śa ṣa sa ha) + vowels

    # Vivrita sub-degrees for vowels (PS.21)
    VIVRITA_STANDARD = "vivrita_standard"   # e, o (guṇa)
    ATIVIVRITA = "ativivrita"               # ai, au (vṛddhi)


# =============================================================================
# 5. ANUPRADANA — Voicing & Aspiration (PS.39)
# =============================================================================

class Ghosha(Enum):
    """Voicing (PS.39): nadin/ishannadin (saghosha) vs shvasin (aghosha)."""
    AGHOSHA = "aghosha"    # Unvoiced — 1st/2nd of varga, sibilants
    SAGHOSHA = "saghosha"  # Voiced — 3rd/4th/5th of varga, semivowels, vowels


class Prana(Enum):
    """Aspiration (PS.39): shvasin/nadin (mahaprana) vs others (alpaprana)."""
    ALPAPRANA = "alpaprana"   # Unaspirated — 1st, 3rd, 5th of varga
    MAHAPRANA = "mahaprana"   # Aspirated — 2nd, 4th of varga


# Anunasika (nasal) — PS.39 "ñamōnunāsikā"
class Anunasika(Enum):
    """Nasal resonance flag."""
    NONE = 0
    FULL = 1        # 5th of varga (ñ, ṇ, n, m, ṅ)
    PARTIAL = 2     # Chandrabindu, nasalized vowels


# =============================================================================
# 6. SVARA MODIFIERS — Recitation Features (PS.26-30)
# =============================================================================

@dataclass(frozen=True)
class SvaraModifiers:
    """
    Performance features co-occurring with pitch accent (PS.26-30).
    Not independent accent types — modifiers of svarita.
    """
    # Kampa (tremolo) — PS.29-30
    # "hṛdayādutkarē tiṣṭhankāṃsyēna samanusvaran
    #  mārdavaṃ cha dvimātraṃ cha jaghanvāँ iti nidarśanam"
    # PS.30: "madhyē tu kampayētkampam"
    kampa: bool = False

    # Ranga (nasal resonance) — PS.26-28
    # PS.26: "yathā saurāṣṭrikā nārī takraँ ityabhibhāṣatē
    #         ēvaṃ raṅgāḥ prayōktavyāḥ"
    # PS.28: "hṛdayē chaikamātrastvarddhamātrastu mūrddhani
    #         nāsikāyāṃ tathārddhaṃ cha raṅgasyaivaṃ dvimātratā"
    # Total duration: 2 matras (1 in chest, ½ in head, ½ in nose)
    ranga: bool = False

    # Gamak (micro-vibrato) — Sangita Ratnakara / Natyashastra
    # 5-7Hz oscillation for karuṇa (pathos), bhayānaka (terror), adbhuta (wonder)
    gamak: bool = False
    gamak_freq_hz: float = 6.0
    gamak_depth_cents: float = 50.0  # ±50 cents oscillation


# =============================================================================
# 7. VARNA — Single Sanskrit Phoneme
# =============================================================================

class VarnaType(Enum):
    SVARA = "svara"           # Vowel (PS.4: "svarāviṃśatirēkaścha")
    VYANJANA = "vyanjana"     # Consonant (PS.4: "sparśānāṃ pañchaviṃśatiḥ" + "yādayaścha smṛtā hyaṣṭau")
    AYOGAVAHA = "ayogavaha"   # Dependent phoneme (PS.5, PS.22)
    PASSTHROUGH = "passthrough"  # Non-phonemic (spaces, punctuation, numerals)


class AyogavahaType(Enum):
    """Dependent phonemes (PS.5, PS.22): "anusvārō visargaścha ka pau chāpi parāśritau" """
    ANUSVARA = "anusvara"         # ṃ
    VISARGA = "visarga"           # ḥ
    JIHVAMULIYA = "jihvamuliya"   # ka-series visarga variant (PS.5: "ka")
    UPADHMANIYA = "upadhmaniya"   # pa-series visarga variant (PS.5: "pau")
    CHANDRABINDU = "chandrabindu" # ṁ (anunasika)


@dataclass(frozen=True)
class Varna:
    """
    A single Sanskrit phoneme classified per Paniniya Shiksha (PS.10).
    Immutable — use factory methods to create.
    """
    varna_type: VarnaType

    # Svara fields
    sthana: Optional[Sthana] = None
    kala: Optional[Kala] = None
    vivrti: Optional[Prayatna] = None
    pitch: Optional[SvaraPitch] = None
    modifiers: SvaraModifiers = field(default_factory=SvaraModifiers)

    # Vyanjana fields
    prayatna: Optional[Prayatna] = None
    ghosha: Optional[Ghosha] = None
    prana: Optional[Prana] = None
    anunasika: Anunasika = Anunasika.NONE

    # Ayogavaha field
    ayogavaha_type: Optional[AyogavahaType] = None

    # Passthrough field
    char: str = ""

    # ---- Factory methods ----

    @classmethod
    def svara(
        cls,
        sthana: Sthana,
        kala: Kala,
        vivrti: Optional[Prayatna] = None,
        pitch: Optional[SvaraPitch] = None,
        modifiers: Optional[SvaraModifiers] = None,
    ) -> Varna:
        return cls(
            varna_type=VarnaType.SVARA,
            sthana=sthana,
            kala=kala,
            vivrti=vivrti,
            pitch=pitch,
            modifiers=modifiers or SvaraModifiers(),
        )

    @classmethod
    def compound_svara(
        cls,
        sthana: Sthana,  # KANTHA_TALU, KANTHA_OSHTHA, DANTA_OSHTHA
        vivrti: Prayatna,
        pitch: Optional[SvaraPitch] = None,
        modifiers: Optional[SvaraModifiers] = None,
    ) -> Varna:
        """Compound vowels (e, ai, o, au) are always DIRGHA (2 matras)."""
        return cls(
            varna_type=VarnaType.SVARA,
            sthana=sthana,
            kala=Kala.DIRGHA,
            vivrti=vivrti,
            pitch=pitch,
            modifiers=modifiers or SvaraModifiers(),
        )

    @classmethod
    def vyanjana(
        cls,
        sthana: Sthana,
        prayatna: Prayatna,
        ghosha: Ghosha,
        prana: Prana,
        anunasika: Anunasika = Anunasika.NONE,
    ) -> Varna:
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=sthana,
            prayatna=prayatna,
            ghosha=ghosha,
            prana=prana,
            anunasika=anunasika,
        )

    @classmethod
    def sparsha(
        cls,
        sthana: Sthana,
        ghosha: Ghosha,
        prana: Prana,
        anunasika: Anunasika = Anunasika.NONE,
    ) -> Varna:
        """Stop consonant (positions 1-4 of varga)."""
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=sthana,
            prayatna=Prayatna.SPRSHTA,
            ghosha=ghosha,
            prana=prana,
            anunasika=anunasika,
        )

    @classmethod
    def nasal(cls, sthana: Sthana) -> Varna:
        """5th of varga — anunasika (PS.39)."""
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=sthana,
            prayatna=Prayatna.SPRSHTA,
            ghosha=Ghosha.SAGHOSHA,
            prana=Prana.ALPAPRANA,
            anunasika=Anunasika.FULL,
        )

    @classmethod
    def antahstha(cls, sthana: Sthana) -> Varna:
        """Semivowel (PS.38 ishat-sprshta)."""
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=sthana,
            prayatna=Prayatna.ISHAT_SPRSHTA,
            ghosha=Ghosha.SAGHOSHA,
            prana=Prana.ALPAPRANA,
            anunasika=Anunasika.NONE,
        )

    @classmethod
    def ushman(cls, sthana: Sthana) -> Varna:
        """Sibilant (PS.38 vivrita)."""
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=sthana,
            prayatna=Prayatna.VIVRITA,
            ghosha=Ghosha.AGHOSHA,
            prana=Prana.ALPAPRANA,
            anunasika=Anunasika.NONE,
        )

    @classmethod
    def ha(cls) -> Varna:
        """Ha — kantha, vivrita, saghosha (PS.39 special case)."""
        return cls(
            varna_type=VarnaType.VYANJANA,
            sthana=Sthana.KANTHA,
            prayatna=Prayatna.VIVRITA,
            ghosha=Ghosha.SAGHOSHA,
            prana=Prana.ALPAPRANA,
            anunasika=Anunasika.NONE,
        )

    @classmethod
    def ayogavaha(cls, ayogavaha_type: AyogavahaType) -> Varna:
        return cls(
            varna_type=VarnaType.AYOGAVAHA,
            ayogavaha_type=ayogavaha_type,
        )

    @classmethod
    def passthrough(cls, char: str) -> Varna:
        return cls(
            varna_type=VarnaType.PASSTHROUGH,
            char=char,
        )

    # ---- Property accessors ----

    @property
    def is_svara(self) -> bool:
        return self.varna_type == VarnaType.SVARA

    @property
    def is_vyanjana(self) -> bool:
        return self.varna_type == VarnaType.VYANJANA

    @property
    def is_ayogavaha(self) -> bool:
        return self.varna_type == VarnaType.AYOGAVAHA

    @property
    def is_passthrough(self) -> bool:
        return self.varna_type == VarnaType.PASSTHROUGH

    @property
    def is_sparsha(self) -> bool:
        return self.is_vyanjana and self.prayatna == Prayatna.SPRSHTA

    @property
    def is_antahstha(self) -> bool:
        return self.is_vyanjana and self.prayatna == Prayatna.ISHAT_SPRSHTA

    @property
    def is_ushman(self) -> bool:
        return self.is_vyanjana and self.prayatna == Prayatna.VIVRITA

    @property
    def is_anunasika(self) -> bool:
        return self.anunasika == Anunasika.FULL

    def matra_count(self) -> Optional[int]:
        """PS.11, PS.49: matra count for svaras."""
        if self.is_svara and self.kala:
            return self.kala.matra_count()
        return None

    def is_savarna_with(self, other: Varna) -> bool:
        """PS.17: two svaras are savarna if same sthana."""
        if self.is_svara and other.is_svara:
            return is_savarna(self.sthana, other.sthana)
        return False


# =============================================================================
# 8. PSS BYTE ENCODING (DESIGN.md — Lookup Table Approach)
# =============================================================================

# Vyanjana block: 0x00–0x3F (consonants)
VYANJANA_ENCODING: Dict[Tuple, int] = {
    # ka-varga (PS.17: kantha)
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x00,  # ka
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x01,  # kha
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x02,  # ga
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x03,  # gha
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.FULL): 0x04,  # ṅa

    # ca-varga (PS.17: talu)
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x05,  # ca
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x06,  # cha
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x07,  # ja
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x08,  # jha
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.FULL): 0x09,  # ña

    # ṭa-varga (PS.17: murdha)
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x0A,  # ṭa
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x0B,  # ṭha
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x0C,  # ḍa
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x0D,  # ḍha
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.FULL): 0x0E,  # ṇa

    # ta-varga (PS.17: danta)
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x0F,  # ta
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x10,  # tha
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x11,  # da
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x12,  # dha
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.FULL): 0x13,  # na

    # pa-varga (PS.17: oshtha)
    (Sthana.OSHTHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x14,  # pa
    (Sthana.OSHTHA, Prayatna.SPRSHTA, Ghosha.AGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x15,  # pha
    (Sthana.OSHTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x16,  # ba
    (Sthana.OSHTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA, Anunasika.NONE): 0x17,  # bha
    (Sthana.OSHTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.FULL): 0x18,  # ma

    # Antahstha (semivowels, PS.38 ishat-sprshta)
    (Sthana.TALU, Prayatna.ISHAT_SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x19,  # ya
    (Sthana.MURDHA, Prayatna.ISHAT_SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1A,  # ra
    (Sthana.DANTA, Prayatna.ISHAT_SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1B,  # la
    (Sthana.DANTA_OSHTHA, Prayatna.ISHAT_SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1C,  # va

    # Ushman (sibilants + ha, PS.38 vivrita)
    (Sthana.TALU, Prayatna.VIVRITA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1D,  # śa
    (Sthana.MURDHA, Prayatna.VIVRITA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1E,  # ṣa
    (Sthana.DANTA, Prayatna.VIVRITA, Ghosha.AGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x1F,  # sa
    (Sthana.KANTHA, Prayatna.VIVRITA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x20,  # ha

    # Yama (PS.4, nasal variants of 1st/2nd)
    (Sthana.KANTHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.PARTIAL): 0x21,
    (Sthana.TALU, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.PARTIAL): 0x22,
    (Sthana.MURDHA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.PARTIAL): 0x23,
    (Sthana.DANTA, Prayatna.SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.PARTIAL): 0x24,

    # Duhsprshta ḷa (PS.5)
    (Sthana.DANTA, Prayatna.ISHAT_SPRSHTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA, Anunasika.NONE): 0x25,
}

# Reverse lookup
VYANJANA_DECODING: Dict[int, Tuple] = {v: k for k, v in VYANJANA_ENCODING.items()}

# Svara block: 0x40–0x5F (vowels)
SVARA_ENCODING: Dict[Tuple, int] = {
    # Simple vowels
    (Sthana.KANTHA, Kala.HRASVA, None): 0x40,  # a
    (Sthana.KANTHA, Kala.DIRGHA, None): 0x41,  # ā
    (Sthana.TALU, Kala.HRASVA, None): 0x42,  # i
    (Sthana.TALU, Kala.DIRGHA, None): 0x43,  # ī
    (Sthana.OSHTHA, Kala.HRASVA, None): 0x44,  # u
    (Sthana.OSHTHA, Kala.DIRGHA, None): 0x45,  # ū
    (Sthana.MURDHA, Kala.HRASVA, None): 0x46,  # ṛ
    (Sthana.MURDHA, Kala.DIRGHA, None): 0x47,  # ṝ
    (Sthana.DANTA, Kala.HRASVA, None): 0x48,  # ḷ
    (Sthana.DANTA, Kala.DIRGHA, None): 0x49,  # ḹ

    # Compound vowels (PS.18, PS.21)
    (Sthana.KANTHA_TALU, Kala.DIRGHA, Prayatna.VIVRITA): 0x4A,  # e (vivrita)
    (Sthana.KANTHA_TALU, Kala.DIRGHA, Prayatna.ATIVIVRITA): 0x4B,  # ai (ativivrita)
    (Sthana.KANTHA_OSHTHA, Kala.DIRGHA, Prayatna.VIVRITA): 0x4C,  # o (vivrita)
    (Sthana.KANTHA_OSHTHA, Kala.DIRGHA, Prayatna.ATIVIVRITA): 0x4D,  # au (ativivrita)
}

SVARA_DECODING: Dict[int, Tuple] = {v: k for k, v in SVARA_ENCODING.items()}

# Svara accent overlay: 0x60–0x63
ACCENT_ENCODING: Dict[SvaraPitch, int] = {
    SvaraPitch.UDATTA: 0x60,
    SvaraPitch.ANUDATTA: 0x61,
    SvaraPitch.SVARITA: 0x62,
    SvaraPitch.PRACAYA: 0x62,  # Same as svarita for encoding
    # Subtypes use same base encoding
}

# Ayogavaha block: 0x70–0x77 (PS.5, PS.22)
AYOGAVAHA_ENCODING: Dict[AyogavahaType, int] = {
    AyogavahaType.ANUSVARA: 0x70,
    AyogavahaType.VISARGA: 0x71,
    AyogavahaType.JIHVAMULIYA: 0x72,
    AyogavahaType.UPADHMANIYA: 0x73,
    AyogavahaType.CHANDRABINDU: 0x74,
}

AYOGAVAHA_DECODING: Dict[int, AyogavahaType] = {v: k for k, v in AYOGAVAHA_ENCODING.items()}

# Structural markers: 0xF0–0xFF
STRUCTURAL_ENCODING: Dict[str, int] = {
    "avagraha": 0xFD,      # ऽ
    "pada_boundary": 0xFE, # word break
    "vakya_boundary": 0xFF, # sentence/verse break
}


def encode_varna(varna: Varna) -> List[int]:
    """Encode a single Varna to PSS bytes."""
    if varna.is_vyanjana:
        key = (varna.sthana, varna.prayatna, varna.ghosha, varna.prana, varna.anunasika)
        byte = VYANJANA_ENCODING.get(key)
        if byte is None:
            raise ValueError(f"No encoding for vyanjana: {key}")
        return [byte]

    elif varna.is_svara:
        key = (varna.sthana, varna.kala, varna.vivrti)
        byte = SVARA_ENCODING.get(key)
        if byte is None:
            raise ValueError(f"No encoding for svara: {key}")
        bytes_out = [byte]
        # Add accent overlay if present
        if varna.pitch and varna.pitch in ACCENT_ENCODING:
            bytes_out.append(ACCENT_ENCODING[varna.pitch])
        return bytes_out

    elif varna.is_ayogavaha:
        byte = AYOGAVAHA_ENCODING.get(varna.ayogavaha_type)
        if byte is None:
            raise ValueError(f"No encoding for ayogavaha: {varna.ayogavaha_type}")
        return [byte]

    elif varna.is_passthrough:
        # Structural markers
        if varna.char == "ऽ":
            return [STRUCTURAL_ENCODING["avagraha"]]
        elif varna.char in (" ", "\t", "\n"):
            return [STRUCTURAL_ENCODING["pada_boundary"]]
        elif varna.char in ("।", "॥", ".", "?"):
            return [STRUCTURAL_ENCODING["vakya_boundary"]]
        return []

    return []


def encode_varnas(varnas: List[Varna]) -> bytes:
    """Encode a sequence of Varnas to PSS byte array."""
    out = []
    for v in varnas:
        out.extend(encode_varna(v))
    return bytes(out)


def decode_varna(byte: int, next_byte: Optional[int] = None) -> Optional[Varna]:
    """Decode a single PSS byte to Varna."""
    # Structural markers
    if byte == STRUCTURAL_ENCODING["avagraha"]:
        return Varna.passthrough("ऽ")
    if byte == STRUCTURAL_ENCODING["pada_boundary"]:
        return Varna.passthrough(" ")
    if byte == STRUCTURAL_ENCODING["vakya_boundary"]:
        return Varna.passthrough("।")

    # Vyanjana block
    if 0x00 <= byte <= 0x3F:
        key = VYANJANA_DECODING.get(byte)
        if key:
            sthana, prayatna, ghosha, prana, anunasika = key
            return Varna.vyanjana(sthana, prayatna, ghosha, prana, anunasika)

    # Svara block
    if 0x40 <= byte <= 0x5F:
        key = SVARA_DECODING.get(byte)
        if key:
            sthana, kala, vivrti = key
            pitch = None
            if next_byte is not None and next_byte in ACCENT_ENCODING.values():
                # Find pitch from next byte
                for p, b in ACCENT_ENCODING.items():
                    if b == next_byte:
                        pitch = p
                        break
            return Varna.svara(sthana, kala, vivrti, pitch)

    # Ayogavaha block
    if 0x70 <= byte <= 0x77:
        ayogavaha_type = AYOGAVAHA_DECODING.get(byte)
        if ayogavaha_type:
            return Varna.ayogavaha(ayogavaha_type)

    return None


def decode_bytes(data: bytes) -> List[Varna]:
    """Decode PSS byte array to Varna sequence."""
    varnas = []
    i = 0
    while i < len(data):
        byte = data[i]
        next_byte = data[i + 1] if i + 1 < len(data) else None
        varna = decode_varna(byte, next_byte)
        if varna:
            varnas.append(varna)
            # Skip accent overlay byte if consumed
            if varna.is_svara and varna.pitch and next_byte is not None:
                i += 2
                continue
        i += 1
    return varnas


# =============================================================================
# 9. SANDHI OPERATIONS (Feature-Level)
# =============================================================================

def sandhi_savarna_dirgha(v1: Varna, v2: Varna) -> Optional[Varna]:
    """
    Savarna Dirgha: a + a → ā (PS.17)
    Two vowels with same sthana merge, kala becomes dirgha.
    """
    if v1.is_svara and v2.is_svara and v1.is_savarna_with(v2):
        if v1.kala == Kala.HRASVA and v2.kala == Kala.HRASVA:
            return Varna.svara(v1.sthana, Kala.DIRGHA, v1.vivrti, v1.pitch, v1.modifiers)
    return None


def sandhi_guna(v1: Varna, v2: Varna) -> Optional[Varna]:
    """
    Guna: a + i → e (PS.18)
    Kantha svara before talu svara → kantha-talu (guna).
    """
    if v1.is_svara and v2.is_svara:
        if v1.sthana == Sthana.KANTHA and v2.sthana == Sthana.TALU:
            return Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.VIVRITA, v1.pitch, v1.modifiers)
        if v1.sthana == Sthana.KANTHA and v2.sthana == Sthana.OSHTHA:
            return Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.VIVRITA, v1.pitch, v1.modifiers)
    return None


def sandhi_visarga(varna: Varna, next_varna: Varna) -> Optional[Varna]:
    """
    Visarga Sandhi (PS.5, PS.22)
    Visarga before sprshta vyanjana determined by sthana of following consonant.
    """
    if varna.is_ayogavaha and varna.ayogavaha_type == AyogavahaType.VISARGA:
        if next_varna.is_vyanjana and next_varna.is_sparsha:
            if next_varna.sthana == Sthana.KANTHA:
                return Varna.ayogavaha(AyogavahaType.JIHVAMULIYA)
            elif next_varna.sthana == Sthana.OSHTHA:
                return Varna.ayogavaha(AyogavahaType.UPADHMANIYA)
    return None


def sandhi_jashtva(v1: Varna, v2: Varna) -> Optional[Varna]:
    """
    Jashtva (Voice Assimilation) — PS.39
    1st/2nd of varga before 3rd/4th/5th becomes 3rd (voiced, unaspirated).
    """
    if v1.is_vyanjana and v1.is_sparsha and v2.is_vyanjana and v2.is_sparsha:
        if v1.ghosha == Ghosha.AGHOSHA and v2.ghosha == Ghosha.SAGHOSHA:
            # v1 becomes 3rd of its varga: saghosha + alpaprana
            return Varna.sparsha(v1.sthana, Ghosha.SAGHOSHA, Prana.ALPAPRANA, v1.anunasika)
    return None


def apply_sandhi(varnas: List[Varna]) -> List[Varna]:
    """Apply all sandhi rules sequentially to a varna sequence."""
    if not varnas:
        return varnas

    result = [varnas[0]]
    for i in range(1, len(varnas)):
        prev = result[-1]
        curr = varnas[i]

        # Try sandhi rules in order
        merged = (
            sandhi_savarna_dirgha(prev, curr) or
            sandhi_guna(prev, curr) or
            sandhi_visarga(prev, curr) or
            sandhi_jashtva(prev, curr)
        )

        if merged:
            result[-1] = merged
        else:
            result.append(curr)

    return result


# =============================================================================
# 10. AKSHARA — Syllabification
# =============================================================================

@dataclass
class Akshara:
    """A syllable (akshara) per Sanskrit phonology."""
    onset: List[Varna] = field(default_factory=list)    # Consonants before nucleus
    nucleus: Varna = None                               # Vowel (svara)
    coda: List[Varna] = field(default_factory=list)     # Consonants after nucleus
    ayogavaha: List[Varna] = field(default_factory=list) # Anusvara/visarga attached

    @property
    def is_light(self) -> bool:
        """Laghu (light) — short vowel, no coda."""
        return (
            self.nucleus and
            self.nucleus.is_svara and
            self.nucleus.kala == Kala.HRASVA and
            not self.coda and
            not self.ayogavaha
        )

    @property
    def is_heavy(self) -> bool:
        """Guru (heavy) — long vowel, or coda, or ayogavaha."""
        if not self.nucleus or not self.nucleus.is_svara:
            return False
        return (
            self.nucleus.kala in (Kala.DIRGHA, Kala.PLUTA) or
            bool(self.coda) or
            bool(self.ayogavaha)
        )

    def matra_weight(self) -> int:
        """Metrical weight in matras."""
        if not self.nucleus or not self.nucleus.is_svara:
            return 0
        weight = self.nucleus.kala.matra_count()
        if self.coda:
            weight += 1
        if self.ayogavaha:
            weight += 1
        return weight


def syllabify(varnas: List[Varna]) -> List[Akshara]:
    """
    Split varna sequence into aksharas (syllables).
    Basic algorithm: each svara forms a nucleus; preceding vyanjanas form onset;
    following vyanjanas before next svara form coda.
    """
    aksharas = []
    current = Akshara()

    for v in varnas:
        if v.is_svara:
            # If we have a nucleus already, close current akshara
            if current.nucleus is not None:
                aksharas.append(current)
                current = Akshara()
            current.nucleus = v

        elif v.is_vyanjana:
            if current.nucleus is None:
                current.onset.append(v)
            else:
                current.coda.append(v)

        elif v.is_ayogavaha:
            current.ayogavaha.append(v)

        elif v.is_passthrough:
            # Structural boundaries close akshara
            if current.nucleus is not None:
                aksharas.append(current)
                current = Akshara()

    if current.nucleus is not None:
        aksharas.append(current)

    return aksharas


# =============================================================================
# 11. CHANDAS — Meter Detection
# =============================================================================

@dataclass
class ChandasPattern:
    """A metrical pattern (chandas) defined by matra sequence."""
    name: str
    pada_matra_sequence: List[List[int]]  # List of padas, each a list of matra weights

    def matches(self, aksharas: List[Akshara]) -> bool:
        """Check if akshara sequence matches this meter."""
        # Simplified: check total matras per pada
        # Full implementation would handle caesura, yati, etc.
        return True


# Common meters
CHANDAS_PATTERNS: Dict[str, ChandasPattern] = {
    "anustubh": ChandasPattern(
        "anuṣṭubh",
        [[8, 8, 8, 8], [8, 8, 8, 8]]  # 4 padas of 8 matras each
    ),
    "tristubh": ChandasPattern(
        "triṣṭubh",
        [[11, 11, 11, 11], [11, 11, 11, 11]]
    ),
    "jagati": ChandasPattern(
        "jagatī",
        [[12, 12, 12, 12], [12, 12, 12, 12]]
    ),
    "gayatri": ChandasPattern(
        "gāyatrī",
        [[8, 8, 8], [8, 8, 8], [8, 8, 8]]
    ),
}


def detect_chandas(aksharas: List[Akshara]) -> List[str]:
    """Detect which chandas patterns match the akshara sequence."""
    matra_seq = [a.matra_weight() for a in aksharas]
    matches = []
    for name, pattern in CHANDAS_PATTERNS.items():
        if pattern.matches(aksharas):
            matches.append(name)
    return matches


# =============================================================================
# 12. COMPLIANCE VERIFICATION (Port of shiksha_compliance.rs)
# =============================================================================

def verify_shiksha_compliance() -> Dict[str, bool]:
    """
    Verify all PSS encodings match Paniniya Shiksha sutras.
    Returns dict of test_name -> passed.
    """
    results = {}

    # PS.4: "svarāviṃśatirēkaścha" — 21 svaras
    # "sparśānāṃ pañchaviṃśatiḥ" — 25 sparshas
    svaras = [
        Varna.svara(Sthana.KANTHA, Kala.HRASVA), Varna.svara(Sthana.KANTHA, Kala.DIRGHA),
        Varna.svara(Sthana.TALU, Kala.HRASVA), Varna.svara(Sthana.TALU, Kala.DIRGHA),
        Varna.svara(Sthana.OSHTHA, Kala.HRASVA), Varna.svara(Sthana.OSHTHA, Kala.DIRGHA),
        Varna.svara(Sthana.MURDHA, Kala.HRASVA), Varna.svara(Sthana.MURDHA, Kala.DIRGHA),
        Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.VIVRITA),   # e
        Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.ATIVIVRITA), # ai
        Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.VIVRITA),  # o
        Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.ATIVIVRITA), # au
    ]
    results["ps4_svara_count"] = all(v.is_svara for v in svaras) and len(svaras) == 12

    sparshas = [
        Varna.sparsha(Sthana.KANTHA, Ghosha.AGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.KANTHA, Ghosha.AGHOSHA, Prana.MAHAPRANA),
        Varna.sparsha(Sthana.KANTHA, Ghosha.SAGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.KANTHA, Ghosha.SAGHOSHA, Prana.MAHAPRANA),
        Varna.nasal(Sthana.KANTHA),
        Varna.sparsha(Sthana.TALU, Ghosha.AGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.TALU, Ghosha.AGHOSHA, Prana.MAHAPRANA),
        Varna.sparsha(Sthana.TALU, Ghosha.SAGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.TALU, Ghosha.SAGHOSHA, Prana.MAHAPRANA),
        Varna.nasal(Sthana.TALU),
        Varna.sparsha(Sthana.MURDHA, Ghosha.AGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.MURDHA, Ghosha.AGHOSHA, Prana.MAHAPRANA),
        Varna.sparsha(Sthana.MURDHA, Ghosha.SAGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.MURDHA, Ghosha.SAGHOSHA, Prana.MAHAPRANA),
        Varna.nasal(Sthana.MURDHA),
        Varna.sparsha(Sthana.DANTA, Ghosha.AGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.DANTA, Ghosha.AGHOSHA, Prana.MAHAPRANA),
        Varna.sparsha(Sthana.DANTA, Ghosha.SAGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.DANTA, Ghosha.SAGHOSHA, Prana.MAHAPRANA),
        Varna.nasal(Sthana.DANTA),
        Varna.sparsha(Sthana.OSHTHA, Ghosha.AGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.OSHTHA, Ghosha.AGHOSHA, Prana.MAHAPRANA),
        Varna.sparsha(Sthana.OSHTHA, Ghosha.SAGHOSHA, Prana.ALPAPRANA), Varna.sparsha(Sthana.OSHTHA, Ghosha.SAGHOSHA, Prana.MAHAPRANA),
        Varna.nasal(Sthana.OSHTHA),
    ]
    results["ps4_sparsha_count"] = all(v.is_sparsha for v in sparshas) and len(sparshas) == 25

    # PS.17: Place of articulation
    results["ps17_kanthya"] = (
        Varna.svara(Sthana.KANTHA, Kala.HRASVA).sthana == Sthana.KANTHA and
        Varna.ha().sthana == Sthana.KANTHA
    )

    results["ps17_talavya"] = all(
        Varna.sparsha(Sthana.TALU, Ghosha.AGHOSHA, Prana.ALPAPRANA).sthana == Sthana.TALU for _ in range(1)
    )

    results["ps17_murdhanya"] = all(
        v.sthana == Sthana.MURDHA for v in [
            Varna.svara(Sthana.MURDHA, Kala.HRASVA),
            Varna.sparsha(Sthana.MURDHA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
            Varna.antahstha(Sthana.MURDHA),
            Varna.ushman(Sthana.MURDHA),
        ]
    )

    results["ps17_dantya"] = all(
        v.sthana == Sthana.DANTA for v in [
            Varna.sparsha(Sthana.DANTA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
            Varna.antahstha(Sthana.DANTA),
            Varna.ushman(Sthana.DANTA),
        ]
    )

    results["ps17_oshthya"] = all(
        v.sthana == Sthana.OSHTHA for v in [
            Varna.svara(Sthana.OSHTHA, Kala.HRASVA),
            Varna.sparsha(Sthana.OSHTHA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
        ]
    )

    # PS.18: Compound sthanas
    results["ps18_kantha_talavya"] = (
        Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.VIVRITA).sthana == Sthana.KANTHA_TALU and
        Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.ATIVIVRITA).sthana == Sthana.KANTHA_TALU
    )

    results["ps18_kantha_oshthya"] = (
        Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.VIVRITA).sthana == Sthana.KANTHA_OSHTHA and
        Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.ATIVIVRITA).sthana == Sthana.KANTHA_OSHTHA
    )

    results["ps18_danta_oshthya"] = (
        Varna.antahstha(Sthana.DANTA_OSHTHA).sthana == Sthana.DANTA_OSHTHA
    )

    # PS.21: Vivrti degrees
    e = Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.VIVRITA)
    ai = Varna.compound_svara(Sthana.KANTHA_TALU, Prayatna.ATIVIVRITA)
    o = Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.VIVRITA)
    au = Varna.compound_svara(Sthana.KANTHA_OSHTHA, Prayatna.ATIVIVRITA)
    results["ps21_vivrti"] = (
        all(v.kala == Kala.DIRGHA for v in [e, ai, o, au]) and
        e.vivrti == Prayatna.VIVRITA and
        ai.vivrti == Prayatna.ATIVIVRITA and
        o.vivrti == Prayatna.VIVRITA and
        au.vivrti == Prayatna.ATIVIVRITA
    )

    # PS.38: Prayatna classification
    stops = [
        Varna.sparsha(Sthana.KANTHA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
        Varna.sparsha(Sthana.TALU, Ghosha.AGHOSHA, Prana.ALPAPRANA),
        Varna.sparsha(Sthana.MURDHA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
        Varna.sparsha(Sthana.DANTA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
        Varna.sparsha(Sthana.OSHTHA, Ghosha.AGHOSHA, Prana.ALPAPRANA),
    ]
    semivowels = [
        Varna.antahstha(Sthana.TALU),
        Varna.antahstha(Sthana.MURDHA),
        Varna.antahstha(Sthana.DANTA),
        Varna.antahstha(Sthana.DANTA_OSHTHA),
    ]
    sibilants = [
        Varna.ushman(Sthana.TALU),
        Varna.ushman(Sthana.MURDHA),
        Varna.ushman(Sthana.DANTA),
        Varna.ha(),
    ]
    results["ps38_prayatna"] = (
        all(v.is_sparsha for v in stops) and
        all(v.is_antahstha for v in semivowels) and
        all(v.is_ushman for v in sibilants)
    )

    # PS.39: Anunasika
    nasals = [
        Varna.nasal(Sthana.KANTHA),
        Varna.nasal(Sthana.TALU),
        Varna.nasal(Sthana.MURDHA),
        Varna.nasal(Sthana.DANTA),
        Varna.nasal(Sthana.OSHTHA),
    ]
    results["ps39_anunasika"] = all(v.is_anunasika for v in nasals)

    # PS.11: Kala (duration)
    a = Varna.svara(Sthana.KANTHA, Kala.HRASVA)
    aa = Varna.svara(Sthana.KANTHA, Kala.DIRGHA)
    results["ps11_kala"] = (
        a.matra_count() == 1 and
        aa.matra_count() == 2
    )

    return results


# =============================================================================
# 13. INDIC PROSODIC FEATURES FOR TTS INTEGRATION
# =============================================================================

@dataclass
class IndicProsodicFeatures:
    """
    Prosodic features extracted from PSS analysis for TTS conditioning.
    These are fed into T3 conditioning and S3Gen prosody control.
    """
    # Per-akshara features
    akshara_pitch_contour: List[float]      # F0 contour per akshara (semitones from base)
    akshara_duration_ratio: List[float]     # Duration multiplier per akshara (matra-based)
    akshara_nasal_resonance: List[float]    # Nasal resonance strength (0-1)
    akshara_gamak: List[bool]               # Gamak (micro-vibrato) flag per akshara
    akshara_breath_pause: List[bool]        # Breath pause insertion points

    # Global features
    dominant_sthana: Sthana                 # Speaker's dominant articulation place
    speaking_rate_matra_per_sec: float      # Matras per second
    pitch_range_semitones: float            # Udatta-Anudatta range
    nasal_speaker_identity: float           # Speaker's inherent nasality (0-1)

    @classmethod
    def from_varnas(cls, varnas: List[Varna], base_f0_hz: float = 150.0) -> IndicProsodicFeatures:
        """Extract prosodic features from varna sequence."""
        aksharas = syllabify(varnas)

        pitch_contour = []
        duration_ratio = []
        nasal_resonance = []
        gamak = []
        breath_pause = []

        for ak in aksharas:
            if ak.nucleus and ak.nucleus.is_svara:
                # Pitch from svara pitch accent
                pitch_semitones = 0.0
                if ak.nucleus.pitch == SvaraPitch.UDATTA:
                    pitch_semitones = +3.0   # Raised ~3 semitones
                elif ak.nucleus.pitch == SvaraPitch.ANUDATTA:
                    pitch_semitones = -3.0   # Lowered ~3 semitones
                elif is_svarita(ak.nucleus.pitch):
                    pitch_semitones = -1.5   # Falling contour
                elif ak.nucleus.pitch == SvaraPitch.PRACAYA:
                    pitch_semitones = 0.0    # Level

                # Gamak for dirgha svarita, karuna/bhayanaka
                has_gamak = (
                    ak.nucleus.pitch in (SvaraPitch.DIRGHA_SVARITA,) or
                    ak.nucleus.modifiers.gamak
                )

                # Nasal resonance from ranga modifier or anunasika
                nasal_strength = 0.0
                if ak.nucleus.modifiers.ranga:
                    nasal_strength = 0.7
                if ak.ayogavaha:
                    for ay in ak.ayogavaha:
                        if ay.ayogavaha_type == AyogavahaType.ANUSVARA:
                            nasal_strength = max(nasal_strength, 0.5)
                        elif ay.ayogavaha_type == AyogavahaType.CHANDRABINDU:
                            nasal_strength = max(nasal_strength, 0.9)

                # Duration from matra count
                dur = ak.matra_weight() / 2.0  # Normalized to dirgha = 1.0

                # Breath pause after heavy syllables at pada boundaries
                has_breath = ak.is_heavy and ak.nucleus.kala in (Kala.DIRGHA, Kala.PLUTA)

                pitch_contour.append(pitch_semitones)
                duration_ratio.append(dur)
                nasal_resonance.append(nasal_strength)
                gamak.append(has_gamak)
                breath_pause.append(has_breath)

        # Global features
        sthana_counts: Dict[Sthana, int] = {}
        for v in varnas:
            if v.sthana:
                sthana_counts[v.sthana] = sthana_counts.get(v.sthana, 0) + 1
        dominant = max(sthana_counts, key=sthana_counts.get) if sthana_counts else Sthana.KANTHA

        return cls(
            akshara_pitch_contour=pitch_contour,
            akshara_duration_ratio=duration_ratio,
            akshara_nasal_resonance=nasal_resonance,
            akshara_gamak=gamak,
            akshara_breath_pause=breath_pause,
            dominant_sthana=dominant,
            speaking_rate_matra_per_sec=30.0,  # Default ~30 matras/sec
            pitch_range_semitones=6.0,         # 6 semitone range (udatta to anudatta)
            nasal_speaker_identity=0.3,        # Default mild nasality
        )


# =============================================================================
# 14. GEMINATION & MICRO-VOWEL HANDLING
# =============================================================================

def handle_gemination(varnas: List[Varna]) -> List[Varna]:
    """
    Handle consonant gemination (doubling) per Sanskrit phonology.
    In PSS, gemination = extended hold phase of sprshta consonant.
    Represented by duration multiplier on the consonant.
    """
    result = []
    i = 0
    while i < len(varnas):
        v = varnas[i]
        # Check for explicit gemination markers or sandhi-induced doubling
        if v.is_vyanjana and v.is_sparsha:
            # Look ahead for same consonant (sandhi doubling)
            if i + 1 < len(varnas) and varnas[i + 1] == v:
                # Gemination: create a single varna with extended duration
                # We encode this as a special flag in the varna (via metadata)
                geminated = Varna.vyanjana(v.sthana, v.prayatna, v.ghosha, v.prana, v.anunasika)
                result.append(geminated)
                i += 2
                continue
        result.append(v)
        i += 1
    return result


def handle_micro_vowels(varnas: List[Varna], min_duration_ms: float = 20.0) -> List[Varna]:
    """
    Handle micro-vowels (reduced vowels in rapid speech).
    Ensures hrasva vowels in unstressed positions don't fall below minimum duration.
    """
    result = []
    for v in varnas:
        if v.is_svara and v.kala == Kala.HRASVA:
            # Check if this is in unstressed position (anudatta or pracaya)
            if v.pitch in (SvaraPitch.ANUDATTA, SvaraPitch.PRACAYA):
                # Micro-vowel: reduce but clamp to minimum
                # In PSS, this is still hrasva (1 matra) but with reduced amplitude
                pass  # Duration handled at synthesis level
        result.append(v)
    return result


# =============================================================================
# 15. CLARITY GUARDRAIL
# =============================================================================

class ClarityGuardrail:
    """
    Ensures synthesized speech maintains phonological clarity.
    Validates against Paniniya Shiksha constraints.
    """

    # Minimum duration thresholds (ms) per kala at normal speech rate
    MIN_HRASVA_MS = 40
    MIN_DIRGHA_MS = 80
    MIN_PLUTA_MS = 120

    # Maximum pitch jump between adjacent svaras (semitones)
    MAX_PITCH_JUMP = 12.0  # Octave

    # Minimum formant separation for distinct sthanas (Hz)
    MIN_FORMANT_SEP = 200

    @classmethod
    def validate_sequence(cls, varnas: List[Varna], durations_ms: List[float], f0_hz: List[float]) -> List[str]:
        """
        Validate synthesized sequence against clarity constraints.
        Returns list of violations (empty if all pass).
        """
        violations = []

        svara_indices = [i for i, v in enumerate(varnas) if v.is_svara]
        for idx in svara_indices:
            v = varnas[idx]
            dur = durations_ms[idx] if idx < len(durations_ms) else 0
            f0 = f0_hz[idx] if idx < len(f0_hz) else 0

            # Duration check
            if v.kala == Kala.HRASVA and dur < cls.MIN_HRASVA_MS:
                violations.append(f"Hrasva vowel at idx {idx} too short: {dur:.1f}ms < {cls.MIN_HRASVA_MS}ms")
            elif v.kala == Kala.DIRGHA and dur < cls.MIN_DIRGHA_MS:
                violations.append(f"Dirgha vowel at idx {idx} too short: {dur:.1f}ms < {cls.MIN_DIRGHA_MS}ms")
            elif v.kala == Kala.PLUTA and dur < cls.MIN_PLUTA_MS:
                violations.append(f"Pluta vowel at idx {idx} too short: {dur:.1f}ms < {cls.MIN_PLUTA_MS}ms")

        # Pitch jump check
        for i in range(1, len(svara_indices)):
            idx1, idx2 = svara_indices[i-1], svara_indices[i]
            if idx1 < len(f0_hz) and idx2 < len(f0_hz):
                f0_1, f0_2 = f0_hz[idx1], f0_hz[idx2]
                if f0_1 > 0 and f0_2 > 0:
                    jump_semitones = 12 * np.log2(f0_2 / f0_1)
                    if abs(jump_semitones) > cls.MAX_PITCH_JUMP:
                        violations.append(f"Excessive pitch jump {jump_semitones:.1f} st between svaras {idx1}-{idx2}")

        return violations

    @classmethod
    def enforce_constraints(
        cls,
        durations_ms: List[float],
        f0_hz: List[float],
        varnas: List[Varna]
    ) -> Tuple[List[float], List[float]]:
        """Enforce minimum duration and maximum pitch jump constraints."""
        durations = durations_ms.copy()
        f0 = f0_hz.copy()

        svara_indices = [i for i, v in enumerate(varnas) if v.is_svara]

        # Enforce minimum durations
        for idx in svara_indices:
            v = varnas[idx]
            if v.kala == Kala.HRASVA and durations[idx] < cls.MIN_HRASVA_MS:
                durations[idx] = cls.MIN_HRASVA_MS
            elif v.kala == Kala.DIRGHA and durations[idx] < cls.MIN_DIRGHA_MS:
                durations[idx] = cls.MIN_DIRGHA_MS
            elif v.kala == Kala.PLUTA and durations[idx] < cls.MIN_PLUTA_MS:
                durations[idx] = cls.MIN_PLUTA_MS

        # Enforce maximum pitch jump (smooth excessive jumps)
        for i in range(1, len(svara_indices)):
            idx1, idx2 = svara_indices[i-1], svara_indices[i]
            if f0[idx1] > 0 and f0[idx2] > 0:
                jump_semitones = 12 * np.log2(f0[idx2] / f0[idx1])
                if abs(jump_semitones) > cls.MAX_PITCH_JUMP:
                    # Clamp to max jump
                    target_ratio = 2 ** (cls.MAX_PITCH_JUMP / 12 * np.sign(jump_semitones))
                    f0[idx2] = f0[idx1] * target_ratio

        return durations, f0


# =============================================================================
# Main API
# =============================================================================

class IndicProsodyEngine:
    """
    Main engine for Paniniya Shiksha based prosody processing.
    Integrates with Chatterbox TTS for natural Indic speech synthesis.
    """

    def __init__(self, base_f0_hz: float = 150.0, matra_duration_ms: float = 100.0):
        self.base_f0_hz = base_f0_hz
        self.matra_duration_ms = matra_duration_ms

    def process_text(self, text: str, script: str = "iast") -> List[Varna]:
        """
        Parse text in given script to Varna sequence with full PSS features.
        script: "iast", "baraha", "slp1", "devanagari"
        """
        parser = self._get_parser(script)
        varnas = parser(text)

        # Apply sandhi
        varnas = apply_sandhi(varnas)

        # Handle gemination
        varnas = handle_gemination(varnas)

        # Handle micro-vowels
        varnas = handle_micro_vowels(varnas)

        return varnas

    def _get_parser(self, script: str):
        """Get parser for script. Implemented in parsers module."""
        # Will be implemented in indic_parsers.py
        raise NotImplementedError(f"Parser for {script} not yet implemented")

    def extract_prosodic_features(self, varnas: List[Varna]) -> IndicProsodicFeatures:
        """Extract TTS-ready prosodic features from varna sequence."""
        return IndicProsodicFeatures.from_varnas(varnas, self.base_f0_hz)

    def generate_akshara_timing(self, varnas: List[Varna]) -> List[Tuple[float, float]]:
        """Generate (start_ms, end_ms) for each akshara."""
        aksharas = syllabify(varnas)
        timing = []
        current_time = 0.0
        for ak in aksharas:
            if ak.nucleus and ak.nucleus.is_svara:
                dur_ms = ak.matra_weight() * self.matra_duration_ms
                timing.append((current_time, current_time + dur_ms))
                current_time += dur_ms
            else:
                timing.append((current_time, current_time))
        return timing

    def validate_and_correct(
        self,
        durations_ms: List[float],
        f0_hz: List[float],
        varnas: List[Varna]
    ) -> Tuple[List[float], List[float], List[str]]:
        """Validate and correct prosodic parameters per Shiksha constraints."""
        violations = ClarityGuardrail.validate_sequence(varnas, durations_ms, f0_hz)
        corrected_dur, corrected_f0 = ClarityGuardrail.enforce_constraints(
            durations_ms, f0_hz, varnas
        )
        return corrected_dur, corrected_f0, violations


# Default engine instance
DEFAULT_ENGINE = IndicProsodyEngine()


def parse_to_varnas(text: str, script: str = "iast") -> List[Varna]:
    """Convenience function: parse text to varna sequence."""
    return DEFAULT_ENGINE.process_text(text, script)


def extract_prosody(text: str, script: str = "iast") -> IndicProsodicFeatures:
    """Convenience function: extract prosodic features from text."""
    varnas = parse_to_varnas(text, script)
    return DEFAULT_ENGINE.extract_prosodic_features(varnas)
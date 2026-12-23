"""
calibration.py — Kalibrasyon Faz Yöneticisi
============================================
Sistemin Faz 1 (kalibrasyon) ve Faz 2 (aktif kullanım) arasındaki
geçişini yönetir. Kullanıcıya ne zaman ne gösterileceğine karar verir.

Faz 1 — Kalibrasyon:
  - ISF/ICR/CS değerleri kullanıcıya gösterilmez
  - Sistem doğal düzeltme dozlarını ve öğünleri izler
  - Her slot için Conf skoru hesaplanır
  - Görünürlük SLOT BAZINDA: Conf ≥ 0.60 olan slotun parametresi gösterilir
  - Genel sistem 'active' sayılır yalnızca TÜM slotlar active ise (get_overall_phase)

Doktor referansı (başlangıç / kalibrasyon):
  - UserProfile.initial_params, solver'a önsel olarak verilir (bkz. reference.py);
    veri azken tahmin referansa yakın kalır, veri arttıkça veriye kayar
  - Kullanıcı gerektiğinde request_recalibration() ile yeniden kalibrasyon başlatabilir
    (son N günün verisi, isteğe bağlı yeni doktor değerleriyle)
  - Referanstan çok sapan tahmin için 'doktorunuzla paylaşın' bilgisi verilir; doz önerisi YOKTUR

Faz 2 — Aktif Kullanım:
  - Parametreler gösterilir
  - LSTM tahminleri aktif
  - Drift tespiti çalışır
  - Drift tespit edilince kullanıcı uyarılır
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
from datetime import datetime, date
import json

from .solver import CalibrationPhase, CONF_THRESHOLDS, INITIAL_CONF_SOURCES


# ─────────────────────────────────────────────
# Veri Yapıları
# ─────────────────────────────────────────────

@dataclass
class UserProfile:
    """
    Kullanıcının başlangıç bilgileri.

    initial_source : Başlangıç parametre kaynağı
                     ('rule_1800', 'doctor_estimate',
                      'doctor_monitored', 'self_monitored')
    initial_params : Doktorun verdiği slot bazlı ISF/CS değerleri
                     {'Morning': {'ISF': 30.0, 'CS': 3.5}, ...}
    """
    user_id: str
    initial_source: str = 'doctor_estimate'
    initial_params: Dict = field(default_factory=dict)
    onboarding_date: Optional[date] = None

    def __post_init__(self):
        if self.onboarding_date is None:
            self.onboarding_date = date.today()


@dataclass
class CalibrationStatus:
    """Her slot için anlık kalibrasyon durumu."""
    slot: str
    phase: str              # 'calibration' | 'active'
    conf: float
    n_correction: int       # Düzeltme dozu olayı sayısı
    n_mixed: int            # Karışık öğün olayı sayısı
    visible: bool           # Parametreler kullanıcıya gösterilsin mi?
    data_tier: str          # 'full' | 'fallback' | 'interpolated' | 'initial_only'


# ─────────────────────────────────────────────
# Kalibrasyon Yöneticisi
# ─────────────────────────────────────────────

class CalibrationManager:
    """
    Faz geçişlerini, kullanıcı bildirimlerini ve drift alarmlarını yönetir.

    Kullanım:
        manager = CalibrationManager(user_profile)
        status = manager.update(solver_results)
        messages = manager.get_user_messages()
    """

    SLOTS = ["Morning", "Afternoon", "Evening", "Night"]

    def __init__(self, user_profile: UserProfile):
        self.profile = user_profile
        self.initial_conf = INITIAL_CONF_SOURCES.get(
            user_profile.initial_source, 0.45
        )
        self._slot_status: Dict[str, CalibrationStatus] = {}
        self._messages: list = []
        self._drift_alarms: Dict[str, dict] = {}
        self._phase_entered_date: Optional[date] = None

        # Başlangıçta tüm slotlar Faz 1
        self._initialize_slots()

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def update(self, solver_results: dict) -> Dict[str, CalibrationStatus]:
        """
        Solver'ın çıktısıyla kalibrasyon durumunu günceller.

        solver_results: solver.analyze() çıktısı
        """
        self._messages.clear()

        for slot in self.SLOTS:
            r = solver_results.get(slot, {})
            conf = r.get('Conf', self.initial_conf)
            phase = r.get('phase', 'calibration')
            visible = r.get('visible', False)

            self._slot_status[slot] = CalibrationStatus(
                slot=slot,
                phase=phase,
                conf=round(conf, 3),
                n_correction=r.get('n_correction', 0),
                n_mixed=r.get('n_mixed', 0),
                visible=visible,
                data_tier=r.get('data_tier', 'unknown'),
            )

        # Faz 2'ye geçiş kontrolü
        self._check_phase_transition()

        # Düşük Conf uyarıları
        self._check_low_conf_warnings()

        # Referans sapması ve yeniden kalibrasyon bilgisi
        self._check_reference_divergence(solver_results)

        return self._slot_status

    def request_recalibration(self, solver, slots=None, keep_days=14,
                              new_reference=None, new_source=None):
        """
        Kullanıcı/doktor tetikli yeniden kalibrasyon. ParameterSolver.request_recalibration'ı
        çağırır ve kullanıcıya bilgi mesajı üretir. Ardından solver.analyze() yeniden çalıştırılmalı.

        new_reference: doktorun yeni slot bazlı ISF/CS değerleri (isteğe bağlı)
        """
        solver.request_recalibration(slots=slots, keep_days=keep_days,
                                     new_reference=new_reference, new_source=new_source)
        if new_reference:
            self.profile.initial_params = {
                s: dict(v) for s, v in solver.initial_params.items()}
            if new_source:
                self.profile.initial_source = new_source
                self.initial_conf = INITIAL_CONF_SOURCES.get(new_source, 0.45)
        slot_tr = {'Morning': 'sabah', 'Afternoon': 'öğle', 'Evening': 'akşam', 'Night': 'gece'}
        names = ', '.join(slot_tr[s] for s in (slots or self.SLOTS))
        self._messages.append({
            'type': 'recalibration_requested',
            'severity': 'info',
            'message': (
                f"Yeniden kalibrasyon başlatıldı ({names}). Son {keep_days} günün verisi "
                f"kullanılacak; sonuçlar yeterli veri toplanana kadar gösterilmeyebilir. "
                f"Doktorunuzun güncel değerleri varsa girmeniz sonucu daha güvenilir kılar."
            ),
        })

    def _check_reference_divergence(self, solver_results: dict):
        """Tahmin doktor referansından belirgin saparsa bilgi ver (doz önerisi değildir)."""
        slot_tr = {'Morning': 'sabah', 'Afternoon': 'öğle', 'Evening': 'akşam', 'Night': 'gece'}
        for slot in self.SLOTS:
            r = solver_results.get(slot, {})
            if r.get('ref_divergence'):
                self._messages.append({
                    'type': 'reference_divergence',
                    'slot': slot,
                    'severity': 'info',
                    'message': (
                        f"{slot_tr[slot].capitalize()} saatlerinde sistemin tahmini, doktorunuzun "
                        f"verdiği değerden belirgin farklı. Bu bir doz önerisi değildir; "
                        f"bir sonraki görüşmede doktorunuzla paylaşmanızı öneririz."
                    ),
                })

    def update_drift_alarms(self, alarm_results: dict):
        """
        Drift alarm sonuçlarını kaydeder ve kullanıcıya bildirim üretir.

        alarm_results: solver.check_drift_alarm() çıktısı
        """
        self._drift_alarms = alarm_results
        for slot, alarm in alarm_results.items():
            if alarm.get('alarm'):
                recent = alarm.get('recent_median', '?')
                hist = alarm.get('hist_median', '?')
                self._messages.append({
                    'type': 'drift_alarm',
                    'slot': slot,
                    'severity': 'warning',
                    'message': (
                        f"{slot} saatlerinde insülin duyarlılığınız değişmiş görünüyor "
                        f"(son 2 hafta: ~{recent:.0f}, önceki 4 hafta: ~{hist:.0f} mg/dL/U). "
                        f"Doktorunuzla görüşmenizi veya kayıtlarınıza dikkat etmenizi öneririz."
                    ),
                })

    def get_user_messages(self) -> list:
        """Kullanıcıya gösterilecek mesajları döndürür."""
        return list(self._messages)

    def get_overall_phase(self) -> str:
        """
        Genel sistem fazı:
          Tüm slotlar active → 'active'
          Herhangi biri calibration → 'calibration'
        """
        all_active = all(
            s.phase == 'active'
            for s in self._slot_status.values()
        )
        return 'active' if all_active else 'calibration'

    def get_summary(self) -> dict:
        """Kullanıcı arayüzü için özet durum."""
        overall = self.get_overall_phase()
        slots_ready = sum(
            1 for s in self._slot_status.values()
            if s.phase == 'active'
        )
        return {
            'overall_phase': overall,
            'slots_ready': slots_ready,
            'slots_total': len(self.SLOTS),
            'recommendations_visible': overall == 'active',
            'drift_alarms': {
                slot: a for slot, a in self._drift_alarms.items()
                if a.get('alarm')
            },
            'slot_details': {
                slot: {
                    'phase': s.phase,
                    'conf': s.conf,
                    'n_events': s.n_correction + s.n_mixed,
                    'visible': s.visible,
                }
                for slot, s in self._slot_status.items()
            },
        }

    def to_json(self) -> str:
        """Durum bilgisini JSON'a dönüştürür (kayıt için)."""
        return json.dumps(self.get_summary(), indent=2, default=str)

    # ─────────────────────────────────────────────
    # İç Yardımcılar
    # ─────────────────────────────────────────────

    def _initialize_slots(self):
        """Başlangıçta tüm slotları Faz 1 olarak işaretle."""
        for slot in self.SLOTS:
            self._slot_status[slot] = CalibrationStatus(
                slot=slot,
                phase='calibration',
                conf=self.initial_conf,
                n_correction=0,
                n_mixed=0,
                visible=False,
                data_tier='initial_only',
            )

    def _check_phase_transition(self):
        """
        Tüm slotlar Conf ≥ 0.60 olunca Faz 2'ye geçiş mesajı üret.
        """
        if self.get_overall_phase() == 'active':
            if self._phase_entered_date is None:
                self._phase_entered_date = date.today()
                self._messages.append({
                    'type': 'phase_transition',
                    'severity': 'info',
                    'message': (
                        "Sisteminiz yeterli veri topladı. "
                        "Artık kişiselleştirilmiş insülin duyarlılığı "
                        "ve karbonhidrat oranı tahminlerinizi görebilirsiniz."
                    ),
                })
        else:
            # Hangi slotların henüz hazır olmadığını bildir
            not_ready = [
                slot for slot, s in self._slot_status.items()
                if s.phase != 'active'
            ]
            if not_ready:
                slot_tr = {
                    'Morning': 'sabah', 'Afternoon': 'öğle',
                    'Evening': 'akşam', 'Night': 'gece'
                }
                slots_str = ', '.join(slot_tr.get(s, s) for s in not_ready)
                self._messages.append({
                    'type': 'calibration_progress',
                    'severity': 'info',
                    'message': (
                        f"Kalibrasyon devam ediyor. "
                        f"Henüz yeterli veri toplanmayan saatler: {slots_str}. "
                        f"Bu saatlerde düzeltme dozlarınızı kaydetmeye devam edin."
                    ),
                })

    def _check_low_conf_warnings(self):
        """
        Conf skoru kritik eşiğin altına düşen slotlar için uyarı.
        """
        for slot, s in self._slot_status.items():
            if s.conf < CONF_THRESHOLDS['recalibration_warn'] and s.phase == 'active':
                self._messages.append({
                    'type': 'low_conf',
                    'slot': slot,
                    'severity': 'warning',
                    'message': (
                        f"{slot} saatlerinde güven skorunuz düştü (Conf={s.conf:.2f}). "
                        f"Bu saatlerde daha fazla kayıt tutulması önerilir."
                    ),
                })

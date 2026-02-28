"""
Database models for CardioScan.
Tables:
  user        — stores accounts (doctor / patient)
  prediction  — stores every prediction linked to a user
"""

from datetime import datetime
from extensions import db, login_manager
from flask_login import UserMixin


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


class User(db.Model, UserMixin):
    __tablename__ = 'user'

    id           = db.Column(db.Integer, primary_key=True)
    username     = db.Column(db.String(80),  unique=True, nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    password     = db.Column(db.String(200), nullable=False)          # bcrypt hash
    role         = db.Column(db.String(20),  nullable=False, default='patient')  # 'doctor' | 'patient'
    created_at   = db.Column(db.DateTime,    default=datetime.utcnow)

    predictions  = db.relationship('Prediction', backref='user', lazy=True,
                                   cascade='all, delete-orphan')

    def set_password(self, plain):
        from extensions import bcrypt
        self.password = bcrypt.generate_password_hash(plain).decode('utf-8')

    def check_password(self, plain):
        from extensions import bcrypt
        return bcrypt.check_password_hash(self.password, plain)

    @property
    def is_doctor(self):
        return self.role == 'doctor'

    def __repr__(self):
        return f'<User {self.username} ({self.role})>'


class Prediction(db.Model):
    __tablename__ = 'prediction'

    id           = db.Column(db.Integer, primary_key=True)
    user_id      = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)

    # Raw input values
    age          = db.Column(db.Integer)
    sex          = db.Column(db.Integer)
    cp           = db.Column(db.Integer)
    trestbps     = db.Column(db.Integer)
    chol         = db.Column(db.Integer)
    fbs          = db.Column(db.Integer)
    restecg      = db.Column(db.Integer)
    thalach      = db.Column(db.Integer)
    exang        = db.Column(db.Integer)
    oldpeak      = db.Column(db.Float)
    slope        = db.Column(db.Integer)
    ca           = db.Column(db.Integer)
    thal         = db.Column(db.Integer)

    # Result
    probability  = db.Column(db.Float,   nullable=False)
    has_disease  = db.Column(db.Boolean, nullable=False)

    def to_dict(self):
        return {
            'id':          self.id,
            'created_at':  self.created_at.isoformat(),
            'probability': self.probability,
            'has_disease': self.has_disease,
            'patient_name': self.user.username,
            'data': {
                'age':      self.age,
                'sex':      self.sex,
                'cp':       self.cp,
                'trestbps': self.trestbps,
                'chol':     self.chol,
                'fbs':      self.fbs,
                'restecg':  self.restecg,
                'thalach':  self.thalach,
                'exang':    self.exang,
                'oldpeak':  self.oldpeak,
                'slope':    self.slope,
                'ca':       self.ca,
                'thal':     self.thal,
            }
        }


class Appointment(db.Model):
    __tablename__ = 'appointment'

    id           = db.Column(db.Integer, primary_key=True)
    patient_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    doctor_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    requested_at = db.Column(db.DateTime, default=datetime.utcnow)
    preferred_dt = db.Column(db.String(120), nullable=False)   # free-text slot patient picks
    reason       = db.Column(db.String(300), default='')
    status       = db.Column(db.String(20), default='pending') # pending | approved | rejected
    doctor_note  = db.Column(db.String(300), default='')
    updated_at   = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    patient = db.relationship('User', foreign_keys=[patient_id], backref='appointments_as_patient')
    doctor  = db.relationship('User', foreign_keys=[doctor_id],  backref='appointments_as_doctor')

    def to_dict(self):
        return {
            'id':           self.id,
            'patient':      self.patient.username,
            'doctor':       self.doctor.username,
            'preferred_dt': self.preferred_dt,
            'reason':       self.reason,
            'status':       self.status,
            'doctor_note':  self.doctor_note,
            'requested_at': self.requested_at.isoformat(),
        }
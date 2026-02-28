"""
Shared extension instances.
Imported by both app.py and models.py to avoid circular imports.
"""
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager
from flask_bcrypt import Bcrypt

db           = SQLAlchemy()
login_manager = LoginManager()
bcrypt       = Bcrypt()

login_manager.login_view        = 'auth.login'
login_manager.login_message     = 'Please log in to access CardioScan.'
login_manager.login_message_category = 'info'
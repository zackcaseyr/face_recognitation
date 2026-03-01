from app import create_app
from app.db_ops import create_user
from app.models import User

app = create_app()

with app.app_context():
    if not User.query.filter_by(username="admin").first():
        create_user("admin", "admin123", "admin")
        print("Created default admin user: admin/admin123")
    if not User.query.filter_by(username="staff").first():
        create_user("staff", "staff123", "staff")
        print("Created default staff user: staff/staff123")

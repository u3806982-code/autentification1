#!/usr/bin/env sh
# Генерирует .env со случайными секретами (Linux/macOS).
set -eu
cd "$(dirname "$0")/.."
[ -f .env ] && { echo ".env уже существует"; exit 0; }
umask 077
cat > .env <<EOT
POSTGRES_PASSWORD=$(openssl rand -hex 16)
TEMPLATE_KEY=$(openssl rand -base64 32)
CAD_CLIENT_SECRET=$(openssl rand -hex 24)
DEMO_MODE=true
BOOTSTRAP_ADMIN_LOGIN=admin
EOT
echo "Создан .env"

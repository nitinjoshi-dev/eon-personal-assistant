-- PostgreSQL Initialization Script for EON AI Agent
-- This script runs automatically when the PostgreSQL container starts for the first time

-- Create UUID extension (useful for generating UUIDs)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Grant all privileges on the database to the user
-- (The database and user are already created by the POSTGRES_DB and POSTGRES_USER env vars)
GRANT ALL PRIVILEGES ON DATABASE eon_db TO eon_user;

-- Grant schema permissions
GRANT ALL PRIVILEGES ON SCHEMA public TO eon_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON TABLES TO eon_user;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON SEQUENCES TO eon_user;

-- Log successful initialization
DO $$
BEGIN
    RAISE NOTICE 'EON AI Agent database initialized successfully';
END $$;

SELECT 'Database initialized successfully' as status;


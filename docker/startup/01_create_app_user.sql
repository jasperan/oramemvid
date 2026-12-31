-- Runs as SYSDBA each time the container starts. Creates the development user
-- that .env.example logs in as; does nothing when the user already exists.
ALTER SESSION SET CONTAINER = FREEPDB1;

DECLARE
    user_count NUMBER;
BEGIN
    SELECT COUNT(*) INTO user_count FROM dba_users WHERE username = 'ORAMEMVID';
    IF user_count = 0 THEN
        EXECUTE IMMEDIATE 'CREATE USER oramemvid IDENTIFIED BY oramemvid_dev '
            || 'DEFAULT TABLESPACE users QUOTA UNLIMITED ON users';
        EXECUTE IMMEDIATE 'GRANT DB_DEVELOPER_ROLE, CREATE MINING MODEL TO oramemvid';
    END IF;
END;
/
EXIT

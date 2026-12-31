-- Healthy only once the startup scripts have finished: the first start restarts
-- the database after it has already opened, to apply the vector memory size.
WHENEVER SQLERROR EXIT FAILURE
DECLARE
    user_count NUMBER;
    vector_memory NUMBER;
BEGIN
    SELECT COUNT(*) INTO user_count FROM dba_users WHERE username = 'ORAMEMVID';
    SELECT TO_NUMBER(value) INTO vector_memory FROM v$parameter WHERE name = 'vector_memory_size';
    IF user_count = 0 OR vector_memory = 0 THEN
        RAISE_APPLICATION_ERROR(-20000, 'startup scripts have not finished');
    END IF;
END;
/
EXIT

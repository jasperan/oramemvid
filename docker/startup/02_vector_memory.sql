-- Runs as SYSDBA each time the container starts. The HNSW index lives in the
-- vector memory area, which is 0 by default; a new size needs one restart.
SET TERMOUT OFF
WHENEVER SQLERROR EXIT SUCCESS
ALTER SESSION SET CONTAINER = CDB$ROOT;

-- Leaves the script here when vector memory already has a size.
DECLARE
    configured NUMBER;
BEGIN
    SELECT TO_NUMBER(value) INTO configured FROM v$parameter WHERE name = 'vector_memory_size';
    IF configured > 0 THEN
        RAISE_APPLICATION_ERROR(-20000, 'vector_memory_size is already set');
    END IF;
END;
/

ALTER SYSTEM SET vector_memory_size = 256M SCOPE = SPFILE;
SHUTDOWN IMMEDIATE
STARTUP
EXIT

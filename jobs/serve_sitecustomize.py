# Supek's Python 3.12.2 has no _sqlite3; vLLM imports sqlite3. Use the bundled build instead.
import sys
import pysqlite3
sys.modules["sqlite3"] = pysqlite3
sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2

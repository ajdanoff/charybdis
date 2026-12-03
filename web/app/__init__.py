import sys

# Ensure both 'web.app.*' and 'app.*' resolve to the exact same module objects
# so SQLAlchemy MetaData never registers tables twice.
sys.modules.setdefault("app", sys.modules[__name__])

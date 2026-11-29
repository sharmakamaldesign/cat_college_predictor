"""Importing this package registers every available college plug-in.

To add a new IIM: create a new subpackage here and import it below so its
``@register_college(...)`` decorator runs.
"""

from . import iima  # noqa: F401  (import triggers registration)
from . import iimm  # noqa: F401  (import triggers registration)
from . import iimc  # noqa: F401  (import triggers registration)
from . import iimb  # noqa: F401  (import triggers registration)
from . import iiml  # noqa: F401  (import triggers registration)
from . import iimshillong  # noqa: F401  (import triggers registration)
from . import iimrohtak  # noqa: F401  (import triggers registration)
from . import iimraipur  # noqa: F401  (import triggers registration)
from . import iimtrichy  # noqa: F401  (import triggers registration)
from . import iimudaipur  # noqa: F401  (import triggers registration)
from . import iimkashipur  # noqa: F401  (import triggers registration)
from . import iimnagpur  # noqa: F401  (import triggers registration)
from . import iimv  # noqa: F401  (import triggers registration)
from . import iimbodhgaya  # noqa: F401  (import triggers registration)
from . import iimamritsar  # noqa: F401  (import triggers registration)
from . import iimsambalpur  # noqa: F401  (import triggers registration)
from . import iimsirmaur  # noqa: F401  (import triggers registration)
from . import iimjammu  # noqa: F401  (import triggers registration)
from . import iimguwahati  # noqa: F401  (import triggers registration)
from . import iimindore  # noqa: F401  (import triggers registration)

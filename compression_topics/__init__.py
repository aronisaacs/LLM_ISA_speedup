"""Compression topics. Importing this package registers every algorithm.

Each topic folder holds that method's scripts, figures, and algorithm code.
The engine looks methods up by name and does not define them.
"""

from compression_topics.checksparse.algorithms import checksparse_l1 as _checksparse_l1  # noqa: F401
from compression_topics.checksparse.algorithms import checksparse_row as _checksparse_row  # noqa: F401
from compression_topics.turboquant_mse.algorithms import turboquant_mse as _turboquant_mse  # noqa: F401
from compression_topics.quantize.algorithms import quantize as _quantize  # noqa: F401
from compression_topics.mixed_precision.algorithms import mixed_precision as _mixed_precision  # noqa: F401
from compression_topics.sparsify.algorithms import sparsify_nm as _sparsify_nm  # noqa: F401
from compression_topics.vector.algorithms import vector_compress as _vector_compress  # noqa: F401
from compression_topics.vector.algorithms import vector_compress_pair as _vector_compress_pair  # noqa: F401

from compression_topics.spatial.algorithms import methods as _spatial  # noqa: F401

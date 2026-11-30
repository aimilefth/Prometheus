

class Ressources:
    """
    Define the ressources of the FPGA
    LUT:              Number of LUT
    FF:               Number of FF
    DSP:              Number of DSP
    BRAM:             Number of BRAM
    partitioning_max: Partitioning max (usually 1024)
    """
    def __init__(self, dtype="float32", array_bitwidths=None):

        self.sizeof = 32
        self.max_axi_bits = 512

        ### RTL
        self.SLR = 1
        self.factor = 1
        self.partitioning_max = 1024
        self.MAX_BUFFER_SIZE = 4096
        self.MAX_UF = 4096
        self.ON_CHIP_MEM_SIZE = 1512000
        ###

        self.DSP = int(9024*self.factor)
        self.BRAM = int(4032*self.factor)

        self.DSP_per_SLR = int(self.DSP/self.SLR)
        self.BRAM_per_SLR = int(self.BRAM/self.SLR)
        self.MEM_PER_SLR = int(self.ON_CHIP_MEM_SIZE/self.SLR)

        self.dtype = "float32"
        self.is_integer = False
        self.default_bits = 32
        self.array_bitwidths = {}
        self.DSP_per_operation = {}
        self.IL = {}
        self.II_seq = 3
        self.pipeline_ii = 2

        self.configure_dtype(dtype, array_bitwidths)

    def configure_dtype(self, dtype="float32", array_bitwidths=None):
        """Configure DSP, latency, II, memory weights, and burst limits for a dtype."""
        self.dtype = dtype
        self.array_bitwidths = {}

        if dtype == "float32":
            self.sizeof = 32
            self.is_integer = False
            self.default_bits = 32
            self.DSP_per_operation = {"+": 2, "-": 2, "*": 3, "=": 0, "/": 0}
            self.IL = {"+": 7, "*": 4, "=": 1, "-": 7, "/": 12}
            self.II_seq = 3
            self.pipeline_ii = 2
        elif dtype == "float64":
            self.sizeof = 64
            self.is_integer = False
            self.default_bits = 64
            self.DSP_per_operation = {"+": 3, "-": 3, "*": 8, "=": 0, "/": 0}
            self.IL = {"+": 5, "*": 6, "=": 1, "-": 5, "/": 12}
            self.II_seq = 3
            self.pipeline_ii = 2
        elif dtype in ("int", "int8", "int8_int32"):
            self.sizeof = 8
            self.is_integer = True
            self.default_bits = 8
            self.array_bitwidths = {"A": 8, "B": 8, "C": 32}
            # Integer MAC fuses addition into the DSP accumulator (1 DSP / MAC).
            self.DSP_per_operation = {"+": 0, "-": 0, "*": 1, "=": 0, "/": 0}
            self.IL = {"+": 1, "*": 1, "=": 1, "-": 1, "/": 12}
            self.II_seq = 1
            self.pipeline_ii = 1
        else:
            raise ValueError(
                f"Unsupported dtype {dtype!r}; expected 'float32', 'float64', 'int', or 'int8_int32'"
            )

        if array_bitwidths:
            for arr, bits in array_bitwidths.items():
                self.array_bitwidths[arr] = int(bits)

    def get_array_bits(self, arr):
        return int(self.array_bitwidths.get(arr, self.default_bits))

    def get_bus_bits(self, arr):
        """Smallest power-of-2 byte width >= array bitwidth (matches m_axi container)."""
        bits = self.get_array_bits(arr)
        if bits <= 8:
            return 8
        if bits <= 16:
            return 16
        if bits <= 32:
            return 32
        return 64

    def get_max_burst(self, arr):
        return max(1, self.max_axi_bits // self.get_bus_bits(arr))

    def get_burst_choices(self, arr):
        max_b = self.get_max_burst(arr)
        choices = []
        b = 1
        while b <= max_b:
            choices.append(b)
            b *= 2
        return choices

    def get_mem_weight(self, arr):
        """On-chip memory weight in 32-bit word units (1.0 for float32, 0.25 for int8)."""
        return self.get_array_bits(arr) / 32.0

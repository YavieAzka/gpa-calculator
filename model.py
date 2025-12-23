import numpy as np

def gauss_jordan_solver(matrix):
    """
    Menyelesaikan SPL Ax = B menggunakan Eliminasi Gauss-Jordan.
    Input: Matriks Augmented (numpy array)
    Output: Vektor solusi x
    """
    n = len(matrix)
    
    # Forward Elimination 
    for i in range(n):
        # Pivoting
        pivot_row = i + np.argmax(np.abs(matrix[i:, i]))
        if i != pivot_row:
            matrix[[i, pivot_row]] = matrix[[pivot_row, i]]
            
        # Scaling
        pivot_val = matrix[i, i]
        if abs(pivot_val) < 1e-10:
            raise ValueError(f"Sistem singular pada baris {i}.")
        matrix[i] = matrix[i] / pivot_val
        
        # Eliminasi
        for j in range(n):
            if i != j:
                factor = matrix[j, i]
                matrix[j] = matrix[j] - factor * matrix[i]
            
    # Solusi adalah kolom terakhir
    return matrix[:, -1]

# INISIALISASI DATA 


# 1. Parameter Global
TARGET_IP_NA = 78.0  # Target Rata-rata Nilai Angka Semester
TOTAL_SKS = 3 + 3 + 3 # Total SKS (Alpro + Probstat + Algeo) = 11 SKS

# Perhitungan Poin Known (D)
# Menghitung poin yang sudah 'diamankan'

# MK 1: Alpro (4 SKS)
# Known: Komponen lain (Bobot 70%) rata-rata 78
points_alpro = 3 * 0.70 * 78 

# MK 2: Probstat (3 SKS)
# Known: Komponen lain (Bobot 70%) rata-rata 88
points_probstat = 3 * 0.70 * 88

# MK 3: Algeo (4 SKS)
# Known Details:
# - UTS (25%): 86
# - Rata Kuis (20%): 74
# - Kehadiran (2.5%): 85
# - Tubes 1 (10%): 100  
points_algeo = 3 * (
    (0.25 * 86) + 
    (0.20 * 74) + 
    (0.025 * 85) + 
    (0.10 * 100)
)

total_points_collected = points_alpro + points_probstat + points_algeo

# Hitung Defisit Target (B_target)
target_total_points = TARGET_IP_NA * TOTAL_SKS
b_target = target_total_points - total_points_collected

print(f"--- ANALISIS AWAL ---")
print(f"Total SKS           : {TOTAL_SKS}")
print(f"Target Poin Total   : {target_total_points:.2f}")
print(f"Poin Terkumpul (D)  : {total_points_collected:.2f}")
print(f"Defisit (B_target)  : {b_target:.2f} (Harus dikejar oleh 5 variabel)\n")

# KONSTRUKSI MATRIKS


# Variabel yang dicari:
# x1: UAS Alpro      (4 SKS, Bobot 0.30) -> Coeff = 1.2
# x2: UAS Probstat   (3 SKS, Bobot 0.30) -> Coeff = 0.9
# x3: UAS Algeo      (4 SKS, Bobot 0.25) -> Coeff = 1.0
# x4: Makalah Algeo  (4 SKS, Bobot 0.075)-> Coeff = 0.3
# x5: Tubes 2 Algeo  (4 SKS, Bobot 0.10) -> Coeff = 0.4

# Baris 1: Persamaan Utama (Koefisien Dampak)
row1 = [
    (3 * 0.30),  # x1
    (3 * 0.30),  # x2
    (3 * 0.25),  # x3
    (3 * 0.075), # x4
    (3 * 0.10)   # x5 (Sisa bobot tubes)
] 
# Append konstanta B_target
row1.append(b_target)

# Baris 2-5: STRATEGI (Constraint)

# Strat 1: UAS Alpro (x1) dan UAS Probstat (x2) setara kesulitannya
# Persamaan: x1 - x2 = 0
strat1 = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0]

# Strat 2: UAS Algeo (x3) biasanya lebih sulit dari Alpro (x1), selisih 5 poin
# Persamaan: x1 - x3 = 5  -> x1 = x3 + 5 (Alpro lebih tinggi)
strat2 = [1.0, 0.0, -1.0, 0.0, 0.0, 5.0]

# Strat 3: Makalah (x4) bisa dimaksimalkan karena take-home, target 90
# Persamaan: x4 = 90
strat3 = [0.0, 0.0, 0.0, 1.0, 0.0, 90.0]

# Strat 4: Tubes 2 (x5) harus sempurna (100) menyeimbangkan Tubes 1
# Persamaan: x5 = 100
strat4 = [0.0, 0.0, 0.0, 0.0, 1.0, 100.0]

# Gabungkan menjadi Matriks Augmented 5x6
augmented_matrix = np.array([
    row1,
    strat1,
    strat2,
    strat3,
    strat4
], dtype=float)

print("--- MATRIKS AUGMENTED ---")
print(augmented_matrix)


# EKSEKUSI

try:
    solusi = gauss_jordan_solver(augmented_matrix)
    
    print("\n--- HASIL REKOMENDASI NILAI (x) ---")
    labels = [
        "x1 (UAS Alpro)     ", 
        "x2 (UAS Probstat)  ", 
        "x3 (UAS Algeo)     ", 
        "x4 (Makalah Algeo) ", 
        "x5 (Tubes 2 Algeo) "
    ]
    
    for label, val in zip(labels, solusi):
        print(f"{label} : {val:.2f}")
        
except ValueError as e:
    print(f"Error: {e}")
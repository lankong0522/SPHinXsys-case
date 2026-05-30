#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <iosfwd>
#include <stdexcept>
#include <type_traits>

template <typename Kernel>
class Array4 {
private:
    std::array<Kernel, 4> data{};

public:
    Array4() = default;
    explicit Array4(Kernel scalar);
    Array4(std::initializer_list<Kernel> list);
    explicit Array4(Kernel x, Kernel y, Kernel z, Kernel w = Kernel{});
    explicit Array4(const std::array<Kernel, 4>& arr);

    // Fast unchecked element access.
    inline Kernel& operator[](std::size_t i) noexcept;
    inline const Kernel& operator[](std::size_t i) const noexcept;

    // Checked element access for debugging or boundary-sensitive code.
    // Throws std::out_of_range if i >= 4.
    inline Kernel& at(std::size_t i);
    inline const Kernel& at(std::size_t i) const;

    inline Kernel& x() noexcept;
    inline const Kernel& x() const noexcept;
    inline Kernel& y() noexcept;
    inline const Kernel& y() const noexcept;
    inline Kernel& z() noexcept;
    inline const Kernel& z() const noexcept;
    inline Kernel& w() noexcept;
    inline const Kernel& w() const noexcept;

    inline Kernel* dataPtr() noexcept;
    inline const Kernel* dataPtr() const noexcept;

    static inline constexpr std::size_t size() noexcept;

    inline void fill(Kernel value) noexcept;

    inline Array4<Kernel>& operator+=(const Array4<Kernel>& other) noexcept;
    inline Array4<Kernel>& operator+=(Kernel scalar) noexcept;

    inline Array4<Kernel>& operator-=(const Array4<Kernel>& other) noexcept;
    inline Array4<Kernel>& operator-=(Kernel scalar) noexcept;

    inline Array4<Kernel>& operator*=(const Array4<Kernel>& other) noexcept;
    inline Array4<Kernel>& operator*=(Kernel scalar) noexcept;

    // Fast unchecked division. Caller must ensure divisor is non-zero.
    inline Array4<Kernel>& operator/=(const Array4<Kernel>& other) noexcept;
    inline Array4<Kernel>& operator/=(Kernel scalar) noexcept;

    inline Array4<Kernel> operator+() const noexcept;
    inline Array4<Kernel> operator-() const noexcept;

    inline Array4<Kernel> operator+(const Array4<Kernel>& other) const noexcept;
    inline Array4<Kernel> operator+(Kernel scalar) const noexcept;

    inline Array4<Kernel> operator-(const Array4<Kernel>& other) const noexcept;
    inline Array4<Kernel> operator-(Kernel scalar) const noexcept;

    inline Array4<Kernel> operator*(const Array4<Kernel>& other) const noexcept;
    inline Array4<Kernel> operator*(Kernel scalar) const noexcept;

    // Fast unchecked division. Caller must ensure divisor is non-zero.
    inline Array4<Kernel> operator/(const Array4<Kernel>& other) const noexcept;
    inline Array4<Kernel> operator/(Kernel scalar) const noexcept;

    inline bool operator==(const Array4<Kernel>& other) const noexcept;
    inline bool operator!=(const Array4<Kernel>& other) const noexcept;

    inline bool nearlyEqual(const Array4<Kernel>& other, Kernel epsilon) const noexcept;

    inline Kernel dot(const Array4<Kernel>& other) const noexcept;
    inline Array4<Kernel> cross(const Array4<Kernel>& other) const noexcept;

    inline Kernel length_square() const noexcept;
    inline Kernel length() const noexcept;

    // Fast unchecked normalization. Caller must ensure non-zero length.
    inline Array4<Kernel> normalized() const noexcept;

    // Checked normalization.
    // Throws std::runtime_error if the vector length is zero.
    inline Array4<Kernel> normalizedSafe() const;

    static inline Array4<Kernel> zero() noexcept;
    static inline Array4<Kernel> one() noexcept;
};

template <typename Kernel>
inline Array4<Kernel> operator+(Kernel scalar, const Array4<Kernel>& arr) noexcept;

template <typename Kernel>
inline Array4<Kernel> operator-(Kernel scalar, const Array4<Kernel>& arr) noexcept;

template <typename Kernel>
inline Array4<Kernel> operator*(Kernel scalar, const Array4<Kernel>& arr) noexcept;

template <typename Kernel>
inline Array4<Kernel> operator/(Kernel scalar, const Array4<Kernel>& arr) noexcept;

template <typename Kernel>
inline std::ostream& operator<<(std::ostream& os, const Array4<Kernel>& arr);

template <typename Kernel>
using Point = Array4<Kernel>;

template <typename Kernel>
using Vector = Array4<Kernel>;

template <typename Index>
using TriangleSurface = Array4<Index>;

template <typename K>
using Triangle = std::array<Array4<K>, 3>;

template <typename K, typename I>
class HexahedronCell {
public:
    std::array<I, 8> pointIndex;
    std::array<K, 8> pointValue;

    HexahedronCell() = default;
    HexahedronCell(const std::array<I, 8>& idx, const std::array<K, 8>& vals) noexcept;

    // Constructor with strict size checking for boundary input validation.
    // Throws std::invalid_argument if idx.size() != 8 or vals.size() != 8.
    HexahedronCell(std::initializer_list<I> idx, std::initializer_list<K> vals);
};

#include "dataStruct.tpp"

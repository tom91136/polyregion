#pragma once

#include <cstddef>

#include "rt_alloc.hpp"

namespace polyregion::rt_reflect::details {

template <typename K, typename V> class HashMap {
  struct Node {
    K key;
    V value;
    __RT_ODR Node *next;
    __RT_ODR Node(const K &k, const V &v) : key(k), value(v), next(nullptr) {}
    __RT_ODR Node(const Node &) = delete;
    __RT_ODR Node &operator=(const Node &) = delete;
  };

  struct Bucket {
    Node *head;
    __RT_ODR Bucket() : head(nullptr) {}
  };

  using HashFunc = size_t (*)(const K &);

  static constexpr size_t MaxBuckets = 1ULL << 30;
  static constexpr float DefaultLoadFactor = 0.75F;
  static constexpr size_t DefaultInitialBucketCount = 1024;
  static constexpr size_t GrowthFactorNum = 5, GrowthFactorDen = 2;

  size_t _minBucketCount, _bucketCount, _size{0};
  float _loadFactor;
  HashFunc _hashFn;
  Bucket *_buckets;

  __RT_ODR void rehash(size_t count) {
    count = count < MaxBuckets ? count : MaxBuckets;
    auto *newBuckets = static_cast<Bucket *>(__RT_ALTERNATIVE(malloc)(count * sizeof(Bucket)));
    for (size_t i = 0; i < count; ++i)
      new (&newBuckets[i]) Bucket();
    for (size_t i = 0; i < _bucketCount; ++i) {
      Node *current = _buckets[i].head;
      while (current) {
        Node *next = current->next;
        const size_t idx = _hashFn(current->key) % count;
        current->next = newBuckets[idx].head;
        newBuckets[idx].head = current;
        current = next;
      }
    }
    __RT_ALTERNATIVE(free)(_buckets);
    _buckets = newBuckets;
    _bucketCount = count;
  }

public:
  __RT_ODR explicit HashMap(const HashFunc hash_func, const float loadFactor = DefaultLoadFactor,
                            const size_t initialBucketCount = DefaultInitialBucketCount)
      : _minBucketCount(initialBucketCount), _bucketCount(initialBucketCount), _loadFactor(loadFactor), _hashFn(hash_func),
        _buckets(static_cast<Bucket *>(__RT_ALTERNATIVE(malloc)(_bucketCount * sizeof(Bucket)))) {
    for (size_t i = 0; i < _bucketCount; ++i)
      new (&_buckets[i]) Bucket();
  }

  __RT_ODR bool emplace(const K &key, const V &value) {
    const size_t hash = _hashFn(key);
    for (const Node *node = _buckets[hash % _bucketCount].head; node; node = node->next) {
      if (node->key == key) return false;
    }
    if (_size >= _bucketCount * _loadFactor) {
      const auto count = _bucketCount * GrowthFactorNum / GrowthFactorDen;
      rehash(count > _minBucketCount ? count : _minBucketCount);
    }
    const size_t idx = hash % _bucketCount;

    Node *newNode = static_cast<Node *>(__RT_ALTERNATIVE(malloc)(sizeof(Node)));
    new (newNode) Node(key, value);
    newNode->next = _buckets[idx].head;
    _buckets[idx].head = newNode;
    ++_size;
    return true;
  }

  __RT_ODR [[nodiscard]] const V *find(const K &key) const {
    const size_t idx = _hashFn(key) % _bucketCount;
    for (const Node *node = _buckets[idx].head; node; node = node->next) {
      if (node->key == key) return &node->value;
    }
    return nullptr;
  }

  template <typename F> __RT_ODR void walk(F f) const {
    for (size_t idx = 0; idx < _bucketCount; ++idx) {
      for (const Node *node = _buckets[idx].head; node; node = node->next) {
        if (f(node->key, &node->value)) return;
      }
    }
  }

  __RT_ODR bool erase(const K &key) {
    const size_t idx = _hashFn(key) % _bucketCount;
    Node *current = _buckets[idx].head;
    Node *prev = nullptr;
    while (current) {
      if (current->key == key) {
        if (prev) prev->next = current->next;
        else _buckets[idx].head = current->next;
        current->~Node();
        __RT_ALTERNATIVE(free)(current);
        --_size;
        return true;
      }
      prev = current;
      current = current->next;
    }
    return false;
  }

  __RT_ODR void clear() {
    for (size_t i = 0; i < _bucketCount; ++i) {
      Node *current = _buckets[i].head;
      while (current) {
        Node *next = current->next;
        current->~Node();
        __RT_ALTERNATIVE(free)(current);
        current = next;
      }
      _buckets[i].head = nullptr;
    }
    _size = 0;
  }

  __RT_ODR ~HashMap() {
    clear();
    __RT_ALTERNATIVE(free)(_buckets);
  }

  __RT_ODR [[nodiscard]] size_t size() const { return _size; }
  __RT_ODR [[nodiscard]] size_t bucket_count() const { return _bucketCount; }

  __RT_ODR HashMap(const HashMap &) = delete;
  __RT_ODR HashMap &operator=(const HashMap &) = delete;
};
} // namespace polyregion::rt_reflect::details
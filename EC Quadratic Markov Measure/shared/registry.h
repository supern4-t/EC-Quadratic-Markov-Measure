#ifndef SHARED_REGISTRY_H
#define SHARED_REGISTRY_H

#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

template <typename Key, typename Base>
class Registry {
public:
    using FactoryFn = std::function<std::unique_ptr<Base>()>;

    static Registry& instance() {
        static Registry reg;
        return reg;
    }

    void registerFactory(Key key, FactoryFn fn) {
        factories_[key] = std::move(fn);
    }

    std::unique_ptr<Base> create(Key key) const {
        auto it = factories_.find(key);
        if (it == factories_.end()) {
            return nullptr;
        }
        return it->second();
    }

    std::vector<Key> keys() const {
        std::vector<Key> result;
        result.reserve(factories_.size());
        for (const auto& kv : factories_) {
            result.push_back(kv.first);
        }
        return result;
    }

private:
    Registry() = default;
    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;

    std::unordered_map<Key, FactoryFn> factories_;
};

#endif // SHARED_REGISTRY_H

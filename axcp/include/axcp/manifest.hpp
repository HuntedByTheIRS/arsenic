#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "axcp/format.hpp"

namespace axcp {

struct ModelEntry {
  std::string file;
  std::string sha256;
  std::uint64_t bytes = 0;
};

struct ShardEntry {
  std::string file;
  std::string sha256;
  std::uint64_t bytes = 0;
  std::uint64_t positions = 0;
  std::uint32_t frames = 0;
  std::uint64_t shard_id = 0;
  std::string model;
};

struct DatasetManifest {
  std::string format = "axcp";
  std::uint16_t version = 1;
  std::uint16_t schema_id = kCurrentSchemaId;
  std::vector<ModelEntry> models;
  std::vector<ShardEntry> shards;
  std::uint64_t positions = 0;
};

bool valid_manifest_relative_path(const std::string& path);

bool load_manifest(const std::string& path, DatasetManifest& manifest,
                   std::string& error);
bool save_manifest(const std::string& path, const DatasetManifest& manifest,
                   std::string& error);
void recompute_manifest_positions(DatasetManifest& manifest);

}  // namespace axcp

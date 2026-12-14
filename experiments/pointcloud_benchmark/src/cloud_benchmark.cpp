#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <octomap/OcTree.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace {
using Point = std::array<double, 3>;
using Key = std::array<int, 3>;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Clock = std::chrono::steady_clock;

Point point(const double* values, int i) {
    return {values[3*i], values[3*i+1], values[3*i+2]};
}
double squared_distance(const Point& a, const Point& b) {
    double x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    return x*x+y*y+z*z;
}
Key key(const Point& p, double size) {
    return {int(std::floor(p[0]/size)), int(std::floor(p[1]/size)), int(std::floor(p[2]/size))};
}
Cloud::Ptr pcl_cloud(const double* values, const std::vector<int>& indices) {
    Cloud::Ptr cloud(new Cloud);
    cloud->reserve(indices.size());
    for (int index : indices) {
        Point p = point(values, index);
        cloud->push_back(pcl::PointXYZ(float(p[0]),float(p[1]),float(p[2])));
    }
    return cloud;
}
double elapsed(Clock::time_point& start) {
    auto now = Clock::now();
    double ms = std::chrono::duration<double,std::milli>(now-start).count();
    start = now;
    return ms;
}
struct Cell {
    Point sum{};
    std::vector<int> indices;
};
bool in_shadow(const octomap::point3d& p, const octomap::point3d& origin,
               const octomap::point3d& center, double radius) {
    const auto ray = p-origin, offset = center-origin;
    const double length_squared = ray.dot(ray);
    if (length_squared <= 0.) return false;
    const double t = std::max(0.,std::min(1.,double(offset.dot(ray))/length_squared));
    const auto closest = ray*float(t)-offset;
    return closest.dot(closest) <= radius*radius;
}
struct Map {
    octomap::OcTree tree;
    int scan_count=0;
    explicit Map(double resolution) : tree(resolution) {}
};
}

// All memory buffers are caller-owned. Distances for the production parity
// branch are exact double precision. The PCL tree is a broad-phase lookup.
extern "C" int filter_cloud(const double* values, int size, const double* center,
    double radius, double range, double leaf, int* local_indices, int* retained_indices,
    int* counts, double* timings, int sor_mean_k, double sor_stddev) {
    try {
        auto start = Clock::now();
        const Point target = point(center,0);
        std::vector<int> local;
        for (int i=0; i<size; ++i) {
            Point p = point(values,i);
            if (squared_distance(p,target) <= (radius+range)*(radius+range))
                local.push_back(i);
        }
        std::copy(local.begin(),local.end(),local_indices);
        counts[0] = int(local.size());
        timings[0]=elapsed(start);

        std::map<Key,Cell> cells;
        for (int i : local) {
            Point p = point(values,i);
            if (!(std::abs(p[0])<2 && std::abs(p[1])<2 && p[2]>-2 && p[2]<2)) continue;
            Cell& cell = cells[key(p,leaf)];
            for(int axis=0;axis<3;++axis) cell.sum[axis]+=p[axis];
            cell.indices.push_back(i);
        }
        std::vector<int> samples;
        for (const auto& entry : cells) {
            int supported=0;
            const auto& k=entry.first;
            for(int x=-1;x<=1;++x)
                for(int y=-1;y<=1;++y)
                    for(int z=-1;z<=1;++z)
                        supported += cells.count({k[0]+x,k[1]+y,k[2]+z});
            if (supported<3) continue;
            auto centroid=entry.second.sum;
            for (double& v:centroid) v/=entry.second.indices.size();
            const auto& indices=entry.second.indices;
            auto choice=std::min_element(indices.begin(),indices.end(),[&](int a,int b){
                return squared_distance(point(values,a),centroid)<squared_distance(point(values,b),centroid);
            });
            samples.push_back(*choice);
        }
        counts[1]=int(samples.size());
        timings[1]=elapsed(start);
        if (samples.empty()) {
            counts[2]=counts[3]=0;
            timings[2]=timings[3]=0.;
            return 0;
        }

        auto cloud = pcl_cloud(values,samples);
        constexpr double search_radius=.015;
        if (sor_mean_k > 0) {
            if (samples.size() <= std::size_t(sor_mean_k)) return -2;
            pcl::StatisticalOutlierRemoval<pcl::PointXYZ> filter;
            filter.setInputCloud(cloud);
            filter.setMeanK(sor_mean_k);
            filter.setStddevMulThresh(sor_stddev);
            std::vector<int> retained;
            filter.filter(retained);
            for(std::size_t i=0;i<retained.size();++i) retained_indices[i]=samples[retained[i]];
            counts[2]=counts[3]=int(retained.size());
            timings[2]=elapsed(start); timings[3]=0.;
            return 0;
        }

        pcl::KdTreeFLANN<pcl::PointXYZ> tree(false);
        tree.setInputCloud(cloud);
        std::vector<std::vector<int>> neighbours(samples.size());
        std::vector<char> supported(samples.size());
        for(std::size_t i=0;i<samples.size();++i) {
            std::vector<int> indices;
            std::vector<float> distances;
            tree.radiusSearch((*cloud)[i],search_radius+1e-6,indices,distances);
            for(int j:indices)
                if(i!=std::size_t(j) && squared_distance(point(values,samples[i]),point(values,samples[j]))
                        <=search_radius*search_radius)
                    neighbours[i].push_back(j);
            supported[i]=neighbours[i].size()>=3;
        }
        counts[2]=std::count(supported.begin(),supported.end(),1);
        timings[2]=elapsed(start);
        std::vector<char> visited(samples.size()), retained(samples.size());
        for(std::size_t seed=0;seed<samples.size();++seed) {
            if(!supported[seed] || visited[seed]) continue;
            std::vector<int> pending{int(seed)}, component;
            visited[seed]=true;
            while(!pending.empty()) {
                int index=pending.back();
                pending.pop_back();
                component.push_back(index);
                for(int next:neighbours[index]) {
                    if(supported[next] && !visited[next]) { visited[next]=true; pending.push_back(next); }
                }
            }
            if(component.size()>=8)
                for(int index:component) retained[index]=true;
        }
        int output=0;
        for(std::size_t i=0;i<samples.size();++i)
            if(retained[i]) retained_indices[output++]=samples[i];
        counts[3]=output;
        timings[3]=elapsed(start);
        return 0;
    } catch(...) { return -1; }
}

extern "C" void* map_create(double resolution,double hit,double miss) {
    auto* map=new Map(resolution);
    map->tree.setProbHit(hit);
    map->tree.setProbMiss(miss);
    return map;
}
extern "C" void map_destroy(void* map) { delete static_cast<Map*>(map); }
extern "C" int map_add(void* instance, const double* values,int count,
    const double* sensor,const double* apple,double radius,int* stats) {
    try {
        auto& map=*static_cast<Map*>(instance);
        auto& tree=map.tree;
        octomap::point3d origin(sensor[0],sensor[1],sensor[2]), center(apple[0],apple[1],apple[2]);
        octomap::KeySet occupied, free;
        octomap::KeyRay ray;
        const double shadow_radius=radius+std::sqrt(3.)*.5*tree.getResolution();
        int occluded_or_unassigned=0;
        // Only measured environment endpoints generate rays. No update is
        // derived from zero depth, missing points, or the target cloud.
        for(int i=0;i<count;++i) {
            auto p=point(values,i);
            octomap::point3d endpoint(p[0],p[1],p[2]);
            octomap::OcTreeKey k;
            if(!tree.coordToKeyChecked(endpoint,k)) continue;
            if(radius>0 && in_shadow(tree.keyToCoord(k),origin,center,shadow_radius)) {
                ++occluded_or_unassigned;
                continue;
            }
            occupied.insert(k);
        }
        // Traverse the original rays, deduplicating free/occupied keys.
        // Firing a ray from a voxel centre can cross a different silhouette.
        for(int i=0;i<count;++i) {
            auto p=point(values,i);
            octomap::point3d endpoint(p[0],p[1],p[2]);
            octomap::OcTreeKey k;
            if(!tree.coordToKeyChecked(endpoint,k) || !occupied.count(k)) continue;
            if(!tree.computeRayKeys(origin,endpoint,ray)) continue;
            for(const auto& q:ray) {
                if(radius>0 && in_shadow(tree.keyToCoord(q),origin,center,shadow_radius)) break;
                free.insert(q);
            }
        }
        for(const auto& k:free) if(!occupied.count(k)) tree.updateNode(k,false,true);
        for(const auto& k:occupied) tree.updateNode(k,true,true);
        tree.updateInnerOccupancy();
        ++map.scan_count;
        stats[0]=int(occupied.size());
        stats[1]=int(free.size());
        stats[2]=int(tree.size());
        stats[3]=occluded_or_unassigned;
        return 0;
    } catch(...) { return -1; }
}
extern "C" void map_query(void* instance,const double* values,int count,int* states) {
    const auto& tree=static_cast<Map*>(instance)->tree;
    for(int i=0;i<count;++i) {
        auto p=point(values,i);
        const auto* node=tree.search(p[0],p[1],p[2]);
        states[i]=!node ? -1 : (tree.isNodeOccupied(node) ? 1 : 0);
    }
}
extern "C" int map_write(void* instance,const char* path) {
    const auto& tree=static_cast<Map*>(instance)->tree;
    return tree.writeBinaryConst(path) ? 0 : -1;
}

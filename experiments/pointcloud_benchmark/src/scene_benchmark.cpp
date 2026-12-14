#include <moveit/planning_scene/planning_scene.h>
#include <octomap/OcTree.h>
#include <octomap_msgs/conversions.h>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
using Box = std::array<double,6>;
using Message = moveit_msgs::msg::PlanningScene;
using Object = moveit_msgs::msg::CollisionObject;

double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
Object shape(std::string id, uint8_t kind, const std::vector<double>& dims, const Box& b) {
    Object o;
    o.id=std::move(id); o.header.frame_id="base_link"; o.operation=Object::ADD;
    o.pose.orientation.w=1;
    shape_msgs::msg::SolidPrimitive primitive;
    primitive.type=kind; primitive.dimensions.assign(dims.begin(),dims.end()); o.primitives.push_back(primitive);
    geometry_msgs::msg::Pose p;
    p.position.x=b[0]; p.position.y=b[1]; p.position.z=b[2]; p.orientation.w=1;
    o.primitive_poses.push_back(p);
    return o;
}
Object box(const std::string& id,const Box& b) {
    return shape(id,shape_msgs::msg::SolidPrimitive::BOX,{2*b[3],2*b[4],2*b[5]},b);
}
void add_anchors(Message& m,const Box& apple,const Box& plane) {
    m.world.collision_objects.push_back(shape("apple",shape_msgs::msg::SolidPrimitive::SPHERE,{apple[3]},apple));
    Box slab=plane;
    for(int a=0;a<3;++a) slab[a]-=.05*plane[a+3];
    slab[3]=slab[4]=2.; slab[5]=.05;
    auto ground=box("ground",slab);
    auto& q=ground.primitive_poses[0].orientation;
    q.w=std::sqrt((1.+plane[5])*.5);
    q.x=-plane[4]/(2*q.w); q.y=plane[3]/(2*q.w);
    m.world.collision_objects.push_back(std::move(ground));
}
std::multiset<Box> contents(const planning_scene::PlanningScene& s) {
    std::multiset<Box> result;
    for(const auto& name:s.getWorld()->getObjectIds()) {
        if(name=="apple" || name=="ground") continue;
        const auto& o=s.getWorld()->getObject(name);
        if(o->shapes_.size()!=1 || o->shapes_[0]->type!=shapes::BOX)
            throw std::runtime_error("Unexpected world shape");
        const auto* b=static_cast<const shapes::Box*>(o->shapes_[0].get());
        const auto& center=o->shape_poses_[0].translation();
        result.insert({center.x(),center.y(),center.z(),b->size[0]/2,b->size[1]/2,b->size[2]/2});
    }
    return result;
}
void validate_anchors(const planning_scene::PlanningScene& scene,const Box& apple) {
    auto object=scene.getWorld()->getObject("apple");
    if(!object || !scene.getWorld()->getObject("ground") || !object->shape_poses_[0].translation().isApprox(
        Eigen::Vector3d(apple[0],apple[1],apple[2]),1e-10))
        throw std::runtime_error("Apple, ground or frame verification failed");
}
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    auto urdf=urdf::parseURDFFile(argv[1]);
    auto srdf=std::make_shared<srdf::Model>();
    if(!urdf || !srdf->initFile(*urdf,argv[2])) return 3;
    auto robot=std::make_shared<moveit::core::RobotModel>(urdf,srdf);
    std::ifstream manifest(argv[3]);
    if(!manifest) return 4;
    std::cout<<std::setprecision(17)<<"group,repeat,frame,warmup,construct_ms,apply_ms,objects,updated_entries,matches\n";
    for(int repeat=0;repeat<3;++repeat) {
        manifest.clear(); manifest.seekg(0);
        planning_scene::PlanningScene incremental(robot), octrees(robot), reused(robot);
        std::map<Box,std::string> last;
        std::size_t ids=0;
        int frame, warmup, count;
        std::string mapfile;
        while(manifest>>frame>>warmup>>count>>mapfile) {
            Box apple{}, plane{};
            for(double& item:apple) manifest>>item;
            for(double& item:plane) manifest>>item;
            std::vector<Box> boxes(count);
            for(auto& b:boxes)
                for(double& item:b) manifest>>item;
            if(!manifest) return 5;
            auto start=Clock::now();
            Message complete;
            add_anchors(complete,apple,plane);
            for(std::size_t i=0;i<boxes.size();++i)
                complete.world.collision_objects.push_back(box("box_"+std::to_string(i),boxes[i]));
            const double construct=ms(start);
            start=Clock::now();
            planning_scene::PlanningScene fresh(robot);
            if(!fresh.setPlanningSceneMsg(complete)) return 6;
            const double full_ms=ms(start);
            auto full=contents(fresh);
            validate_anchors(fresh,apple);
            if(full!=std::multiset<Box>(boxes.begin(),boxes.end())) return 7;
            std::cout<<"D_full,"<<repeat<<','<<frame<<','<<warmup<<','<<construct<<','<<full_ms<<','
                <<count<<','<<count+2<<",1\n";
            start=Clock::now();
            if(!reused.setPlanningSceneMsg(complete)) return 8;
            const double reuse_ms=ms(start);
            validate_anchors(reused,apple);
            if(contents(reused)!=full) return 9;
            std::cout<<"D_reused_full,"<<repeat<<','<<frame<<','<<warmup<<','<<construct<<','<<reuse_ms<<','
                <<count<<','<<count+2<<",1\n";
            start=Clock::now();
            Message diff;
            diff.is_diff=diff.robot_state.is_diff=true;
            add_anchors(diff,apple,plane);
            std::map<Box,std::string> next;
            for(const auto& b:boxes) {
                auto it=last.find(b);
                if(it!=last.end()) next.emplace(b,it->second);
                else {
                    auto name="diff_"+std::to_string(ids++);
                    next.emplace(b,name);
                    diff.world.collision_objects.push_back(box(name,b));
                }
            }
            for(const auto& item:last)
                if(!next.count(item.first)) {
                    Object removal; removal.id=item.second;removal.header.frame_id="base_link";removal.operation=Object::REMOVE;
                    diff.world.collision_objects.push_back(std::move(removal));
                }
            const double diff_build=ms(start);
            start=Clock::now();
            if(!incremental.setPlanningSceneDiffMsg(diff)) return 10;
            const double diff_ms=ms(start);
            validate_anchors(incremental,apple);
            if(contents(incremental)!=full) return 11;
            std::cout<<"D_diff,"<<repeat<<','<<frame<<','<<warmup<<','<<diff_build<<','<<diff_ms<<','
                <<count<<','<<diff.world.collision_objects.size()<<",1\n";
            last=std::move(next);
            if(mapfile=="-") continue;
            start=Clock::now();
            octomap::OcTree tree(mapfile);
            Message map_message;
            map_message.is_diff=map_message.robot_state.is_diff=true;
            auto& m=map_message.world.octomap;
            m.header.frame_id=m.octomap.header.frame_id="base_link";
            m.origin.orientation.w=1;
            if(!octomap_msgs::binaryMapToMsg(tree,m.octomap)) return 12;
            add_anchors(map_message,apple,plane);
            const double octo_build=ms(start);
            start=Clock::now();
            if(!octrees.setPlanningSceneDiffMsg(map_message)) return 13;
            const double octo_ms=ms(start);
            validate_anchors(octrees,apple);
            const auto& collision_octree=octrees.getWorld()->getObject("<octomap>");
            if(!collision_octree || collision_octree->shapes_[0]->type!=shapes::OCTREE) return 14;
            const auto* native=static_cast<const shapes::OcTree*>(collision_octree->shapes_[0].get());
            if(native->octree->getResolution()!=tree.getResolution() || native->octree->size()!=tree.size()) return 15;
            std::cout<<"D_octomap,"<<repeat<<','<<frame<<','<<warmup<<','<<octo_build<<','<<octo_ms<<','
                <<tree.size()<<",3,1\n";
        }
    }
}

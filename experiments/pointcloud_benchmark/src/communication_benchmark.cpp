#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <thread>

using Clock=std::chrono::steady_clock;
using Message=sensor_msgs::msg::PointCloud2;
static std::int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    std::ifstream input(argv[2],std::ios::binary);
    std::vector<uint8_t> recorded{std::istreambuf_iterator<char>(input),{}};
    if(recorded.empty() || recorded.size()%12) return 3;
    rclcpp::init(0,nullptr);
    const bool intraprocess=std::string(argv[1])=="intra";
    rclcpp::NodeOptions options;
    options.use_intra_process_comms(intraprocess);
    auto tx=std::make_shared<rclcpp::Node>("pointcloud_benchmark_tx",options);
    auto rx=std::make_shared<rclcpp::Node>("pointcloud_benchmark_rx",options);
    const std::string name="/orchard_experiment_benchmark/cloud";
    auto pub=tx->create_publisher<Message>(name,10);
    std::int64_t sent=0, latest=-1;
    std::uintptr_t ptr=0;
    bool same_buffer=false;
    auto sub=rx->create_subscription<Message>(name,10,[&](Message::UniquePtr msg){
        if(msg->data!=recorded) throw std::runtime_error("PointCloud2 payload differs");
        latest=now()-sent;
        same_buffer=reinterpret_cast<std::uintptr_t>(msg->data.data())==ptr;
    });
    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(tx);exec.add_node(rx);
    auto deadline=Clock::now()+std::chrono::seconds(3);
    while(pub->get_subscription_count()==0 && Clock::now()<deadline) {
        exec.spin_some();std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if(!pub->get_subscription_count()) return 4;
    std::cout<<"mode,repeat,index,warmup,bytes,latency_us,same_payload_buffer\n";
    for(int repeat=0;repeat<3;++repeat)
        for(int i=0;i<110;++i) {
            auto msg=std::make_unique<Message>();
            msg->height=1;msg->width=recorded.size()/12;msg->point_step=12;msg->row_step=recorded.size();
            msg->header.frame_id="base_link";
            msg->is_dense=true;
            for(uint32_t axis=0;axis<3;++axis) {
                sensor_msgs::msg::PointField field;
                field.name=std::string(1,"xyz"[axis]);
                field.offset=4*axis;
                field.datatype=sensor_msgs::msg::PointField::FLOAT32;
                field.count=1;
                msg->fields.push_back(field);
            }
            msg->data=recorded; ptr=reinterpret_cast<std::uintptr_t>(msg->data.data());
            latest=-1;sent=now();
            pub->publish(std::move(msg));
            while(latest==-1 && now()-sent<500000000)
                exec.spin_some();
            if(latest==-1) return 5;
            std::cout<<argv[1]<<','<<repeat<<','<<i<<','<<(i<10)<<','<<recorded.size()<<','<<latest/1000.<<','<<same_buffer<<'\n';
        }
    rclcpp::shutdown();
}
